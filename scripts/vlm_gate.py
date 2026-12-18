#!/usr/bin/env python3
"""vlm-gate: priority gate in front of one Ollama (epic #3248 F10, #3255). Python 3 stdlib asyncio only.

  /<token>/prod/api/...   priority 0  (the vision drain)
  POST /<token>/operator[/<serving>]/jobs  priority 0, jobs only (operator re-queries, #4565): ordered with prod by
                          arrival, no prod-idle wait or research fit, current resident only (else 409), at most
                          --operator-depth waiting (else 429); never preempts the request in flight; waits behind a lease
  /<token>/study/api/...  priority 1  (sessions, F8 studies)
  /<token>/batch/api/...  priority 2  (selection batches)
  POST /<token>/lease [{"ttlSeconds": n}]   GPU lease for CI (drain, block, unload model) -> {leaseId, ttlSeconds}
  PUT /<token>/lease/<id>                   heartbeat: expiry = min(start + lease_cap, now + the lease's TTL)
  DELETE /<token>/lease/<id>                release
  GET /<token>/queue | /<token>/metrics
  POST /<token>/events                        receive one gate job event {lane, serving, body, correlation?} (#4714)
  GET /<token>/events                         SSE stream of that job's state events back to flap (text/event-stream)
  POST /<token>/<lane>[/<serving>]/api/show   slot-free metadata pass-through (#4104): no admission, resident, switch or job

One request is in flight at a time (OLLAMA_NUM_PARALLEL=1). Next = min (effective priority, arrival).
Every bound is DERIVED from what the gate observes, with documented caps:
  deadline  = the client's X-Deadline-Ms header (flap's derived rung timeout), else --rung-timeout (fallback)
  look      = p95 service time of the last 20 2xx prod requests (else any lane; else deadline/2)
  prod wait = max(0, deadline - look)                past it: 503 {"queued", "retryAfter"}
  aging     = min(AGE_CAP, 10 x look)                one priority level promoted per aging period waited; study and
                                                     batch never rise above priority 1 (prod outranks every promoted one)
  upstream  = 2 x deadline per read                  past it: 504 (Ollama hung); the gate is free again
  drain     = 3 x --rung-timeout                     a lease waits at most this for the in-flight request, then 503
                                                     (one rung timeout past the upstream cut of a hung request)
  lease TTL = min(lease_cap, requested ttlSeconds) or min(lease_cap, max(lease_bootstrap, 1.5 x the longest lease
              RELEASED by DELETE)); the longest lease is kept in a state file (XDG state dir) across restarts
  llama switch (#4115) = every model /api/ps lists is unloaded and the gate waits (<= drain) until none is listed and nvidia-smi
              shows <= --vram-free-mib used, then starts the unit; a failed start is a 502 for its jobs, a switch back to the
              prod resident, and --failed-switch-backoff s without a retry (vlm_gate_switch_failed_total)
  admission = while prod is live (--prod-live-seconds), a research job starts only if its resident's expected service
              (p95 of its research looks; bootstrap 3 x the lane look; unknown = refuse) <= the prod wait bound (#3941); fitsVram:false never starts while prod is live; a prod request's
              X-Prod-Next-At (epoch s) makes it: now + service + switch back <= that tick - the bound (#3976);
              both need prod idle: no prod request for --prod-idle-seconds (120; #4144), a prod waiter yields at the next look
Fail-open: a dead gate means flap types the worker UNREACHABLE.
"""
import argparse, asyncio, hmac, itertools, json, math, os, sys, time, uuid
from collections import deque

LANES = {"prod": 0, "operator": 0, "agent": 0.5, "study": 1, "batch": 2}
SERVINGS = ("ollama", "llama-s1", "llama-s2", "llama-s2-12k", "llama-s2-64k", "llama-s2-128k")
_LLAMA_SERVING_RESIDENTS = {
    "llama-s1": "llama/S1",
    "llama-s2": "llama/S2",
    "llama-s2-12k": "llama/S2-12k",
    "llama-s2-64k": "llama/S2-64k",
    "llama-s2-128k": "llama/S2-128k",
}
PROBE_PATHS = {"api/tags", "api/ps", "api/health", "api/props", "health", "props"}
SWITCH_BOOT = 30.0        # switch cost until a switch into that resident has been measured
AGE_CAP = 1800.0          # documented cap: no request is promoted slower than this period
AGE_FACTOR = 10           # issue: promote after 10 x measured look time
LOOK_Q = 0.95             # the look is the p95 service time: the prod bound must hold for a slow look, not a typical one
TIMEOUT_FACTOR = 2        # upstream read timeout: twice the request's deadline (flap's own margin, x 2)
BOOT_SAMPLES = 3          # [#3941] research looks needed before a resident's own p95 replaces the bootstrap
BOOT_FACTOR = 3           # bootstrap expected service = the measured lane look x this
UNMEASURED_SERVICE = 180.0  # [#4115] conservative service guess for a resident with no research look (observed S1 look: 90 s)
VRAM_POLL = 0.5           # [#4115] seconds between /api/ps + nvidia-smi reads while Ollama releases VRAM
MAX_BODY = 256 * 1024 * 1024


class SwitchFailed(Exception):
    pass


def pct(vals, p):
    if not vals:
        return None
    s = sorted(vals)
    return round(s[min(len(s) - 1, math.ceil(p * len(s)) - 1)], 3)


def resident_key(serving, model, num_ctx=None):
    if serving in _LLAMA_SERVING_RESIDENTS:
        return _LLAMA_SERVING_RESIDENTS[serving]
    # [#3763] Ollama reloads a loaded model whenever options.num_ctx changes, so the ctx is part of what is resident
    key = "ollama/" + (model or "default")
    return key + "@" + str(num_ctx) if num_ctx else key


def resident_model(resident):
    """The resident without its @num_ctx: what a client that only knows its model matches on (#3763)."""
    return resident.split("@", 1)[0] if resident else resident


def is_soft(old, new):
    """[#3789] Same Ollama model, only @num_ctx differs: Ollama resizes its own context on the next request."""
    return bool(old and new and old != new and old.startswith("ollama/") and new.startswith("ollama/")
                and resident_model(old) == resident_model(new))


def num_ctx_of(body):
    try:
        obj = json.loads(body) if body else {}
    except (ValueError, TypeError):
        return None
    opts = obj.get("options") if isinstance(obj, dict) else None
    n = opts.get("num_ctx") if isinstance(opts, dict) else None
    return n if isinstance(n, int) and not isinstance(n, bool) and n > 0 else None


def model_of(body):
    try:
        obj = json.loads(body) if body else {}
    except (ValueError, TypeError):
        return None
    if isinstance(obj, dict):
        model = obj.get("model")
        return model if isinstance(model, str) and model else None
    return None


# The llama-server warmup on this card reserves a vision graph for 1288px. A longer side asks for
# another CUDA buffer (measured 1329 MiB on top of the 4168 MiB weights and the 728 MiB KV cache) and
# cudaMalloc fails. Reloading the model frees nothing useful: the fresh process OOMs on the same frame.
MAX_IMAGE_SIDE = 1280


class ImageGateError(Exception):
    """The frame was read and does not fit the reserved vision graph, and could not be shrunk."""

    def __init__(self, body):
        self.body = body


def _fit_b64(raw):
    """(bytes, {from, to} or None). Unreadable input is left for Ollama to refuse."""
    if not isinstance(raw, str):
        return raw, None
    try:
        from PIL import Image
        import base64, io
    except ImportError:
        return raw, None
    try:
        blob = base64.b64decode(raw)
        im = Image.open(io.BytesIO(blob))
        im.load()
    except Exception:
        return raw, None
    w, h = im.size
    if max(w, h) <= MAX_IMAGE_SIDE:
        return raw, None
    try:
        im = im.convert("RGB")
        im.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE))
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=85)
    except Exception:
        raise ImageGateError({"error": "image_long_side_exceeds_1280", "maxSide": MAX_IMAGE_SIDE,
                              "width": w, "height": h})
    print("vlm-gate: image %dx%d -> %dx%d" % (w, h, im.size[0], im.size[1]), file=sys.stderr, flush=True)
    return base64.b64encode(buf.getvalue()).decode("ascii"), {"from": [w, h], "to": [im.size[0], im.size[1]]}


def fit_images(obj):
    """Shrink every image to the reserved vision graph. Returns the from/to list. Raises ImageGateError."""
    resized = []

    def take(raw):
        out, info = _fit_b64(raw)
        if info:
            resized.append(info)
        return out

    if isinstance(obj, dict) and isinstance(obj.get("images"), list):
        obj["images"] = [take(x) for x in obj["images"]]
    for msg in (obj.get("messages") if isinstance(obj, dict) else None) or []:
        if isinstance(msg, dict) and isinstance(msg.get("images"), list):
            msg["images"] = [take(x) for x in msg["images"]]
    return resized


def pin_keepalive(body):
    """(forwarded body, resize list). The gate keeps the model loaded; a frame over 1280px is shrunk first."""
    try:
        obj = json.loads(body) if body else None
    except (ValueError, TypeError):
        return body, []
    if not isinstance(obj, dict):
        return body, []
    obj["keep_alive"] = -1
    resized = fit_images(obj)
    return json.dumps(obj).encode(), resized


def default_state_file():
    base = os.environ.get("XDG_STATE_HOME") or os.path.join(os.path.expanduser("~"), ".local", "state")
    return os.path.join(base, "vlm-gate", "state.json")


# [#5342] Queue request inspection helpers: keep recent payloads & responses compact, never mutating forwarded bytes.
REQ_RING_CAP = 50
REQ_TEXT_CAP = 32768
RESP_CAPTURE_CAP = 65536
_B64_CHARS = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/=\r\n")


def _sanitize_val(v, key=None):
    if isinstance(v, dict):
        return {k: _sanitize_val(val, k) for k, val in v.items()}
    if isinstance(v, list):
        if key == "images":
            return ["<base64 omitted: %d chars>" % len(x) if isinstance(x, str) and len(x) > 128 else _sanitize_val(x)
                    for x in v]
        return [_sanitize_val(x) for x in v]
    if isinstance(v, str):
        if v.startswith("data:image/") and ";base64," in v[:64]:
            head, b64 = v.split(";base64,", 1)
            return "<%s;base64 omitted: %d chars>" % (head, len(b64))
        if len(v) > 1024 and all(c in _B64_CHARS for c in v[:256]):
            return "<base64 omitted: %d chars>" % len(v)
        if len(v) > REQ_TEXT_CAP:
            return v[:REQ_TEXT_CAP] + "… <truncated>"
        return v
    return v


def sanitize_payload(body):
    if not body:
        return None
    try:
        obj = json.loads(body)
        return _sanitize_val(obj)
    except (ValueError, TypeError):
        raw = body.decode("utf-8", "replace") if isinstance(body, (bytes, bytearray)) else str(body)
        return raw[:8192] + ("… <truncated>" if len(raw) > 8192 else "")


def parse_captured_response(raw, chunked=False, truncated=False):
    if not raw:
        return None, truncated
    data = bytes(raw) if isinstance(raw, (bytes, bytearray)) else str(raw).encode("utf-8", "replace")
    if chunked:
        data = dechunk(data)
    if len(data) > RESP_CAPTURE_CAP:
        data = data[:RESP_CAPTURE_CAP]
        truncated = True
    if not data:
        return None, truncated
    try:
        return _sanitize_val(json.loads(data)), truncated
    except (ValueError, TypeError):
        text = data.decode("utf-8", "replace")
        if len(text) > REQ_TEXT_CAP:
            text = text[:REQ_TEXT_CAP] + "… <truncated>"
            truncated = True
        return text, truncated


def make_req_record(req_id, kind, lane, resident, model, path, body, correlation=None):
    rec = {
        "id": req_id, "kind": kind, "lane": lane, "resident": resident, "model": model, "path": path,
        "state": "queued", "queuedAt": round(time.time(), 3), "startedAt": None, "finishedAt": None,
        "waitSeconds": None, "durationSeconds": None, "status": None, "error": None,
        "payload": sanitize_payload(body), "response": None, "responseTruncated": False,
        "_start_mono": None,
    }
    if correlation:
        rec["correlation"] = correlation
    return rec


def public_req(rec, extra=None):
    out = {k: v for k, v in rec.items() if not k.startswith("_")}
    if extra:
        out.update(extra)
    return out


class Waiter:
    def __init__(self, lane, fut, arrival, seq, resident="ollama/default"):
        self.lane, self.prio, self.fut, self.arrival, self.seq = lane, LANES[lane], fut, arrival, seq
        self.resident = resident
        self.granted = False
        self.req = None


class Gate:
    def __init__(self, a):
        self.a = a
        self.waiters = []
        self.busy = None            # (lane, start) of the in-flight request
        self.seq = itertools.count()
        self.look = {"prod": deque(maxlen=20), "any": deque(maxlen=20)}
        self.rlook = {}             # [#3941] resident -> last 20 research (study / batch) look durations
        self.prod_resident = None   # resident of the latest prod look
        self.prod_last = None       # monotonic end of the last prod 2xx look
        self.prod_seen = None       # [#4144] monotonic arrival of the last prod request, answered or bounced
        self.fits = {}              # resident -> True / False from Ollama /api/ps (absent = unknown)
        self.deferred = 0
        self.prod_deadline = None   # [#4142] latest prod X-Deadline-Ms (s): the wait bound admission protects
        self.prod_next_at = None    # [#3976] epoch seconds of prod's next announced tick (X-Prod-Next-At); latest wins
        self.tasks = set()
        self.admit_timer = None
        self.waits = {l: deque(maxlen=200) for l in LANES}
        self.lease = None           # {"id", "start", "expires", "ttl"}
        self.pending_until = 0.0    # a lease is being set up until then (bounded: drain + unload deadlines)
        self.timer = None
        self.switch_ewma = {}
        self.prewarm_to = None      # [#4142] prod's resident named by the drain announce, switched to once nothing is in flight
        self.prewarming = False     # ... and True until that switch ended
        self.been = set()           # [#4142] residents (and, for Ollama, their models) the gate has been on: a boot resident has no measured switch INTO it
        self.longest_lease = self.load_state()
        self.resident = None
        self.quantum_left = 0.0
        self.quantum_spent = 0.0
        self.switches = 0
        self.switch_failed = {}     # [#4115] resident -> failed switches
        self.backoff_until = {}     # [#4115] resident -> monotonic time before which no switch to it is tried
        self.switch_error = ""
        self.soft_switches = 0
        self.switch_seconds = 0.0
        self.listeners = []         # [#4714] SSE subscribers. asyncio queues; the loop is the only thread
        self.ring = []
        self.event_seq = 0
        load_ring(self)
        self.jobs = load_jobs(self)
        self.active_req = None
        self.recent_reqs = deque(maxlen=REQ_RING_CAP)
        for job in sorted(self.jobs.values(), key=lambda j: j.get("created", 0))[-REQ_RING_CAP:]:
            if job.get("state") in ("done", "failed", "cancelled"):
                resp, trunc = parse_captured_response(job.get("result"))
                rec = {
                    "id": job["id"], "kind": "job", "lane": job.get("lane"), "resident": job.get("resident"),
                    "model": None, "path": job.get("path") or "/api/generate", "state": job["state"],
                    "queuedAt": round(float(job.get("created", 0)), 3), "startedAt": None, "finishedAt": None,
                    "waitSeconds": None, "durationSeconds": None, "status": job.get("status"),
                    "error": job.get("error"), "payload": None, "response": resp, "responseTruncated": trunc,
                }
                if job.get("correlation"):
                    rec["correlation"] = job["correlation"]
                self.recent_reqs.append(rec)

    # ---- persisted state --------------------------------------------------
    def load_state(self):
        try:
            with open(self.a.state_file) as f:
                data = json.load(f)
            self.switch_ewma = {k: float(v) for k, v in (data.get("switchCost") or {}).items()}
            return max(0.0, float(data.get("longestLeaseSeconds", 0.0)))
        except Exception:
            return 0.0

    def save_state(self):
        try:
            os.makedirs(os.path.dirname(self.a.state_file), exist_ok=True)
            tmp = self.a.state_file + ".tmp"
            with open(tmp, "w") as f:
                json.dump({"longestLeaseSeconds": round(self.longest_lease, 3),
                           "switchCost": {k: round(v, 3) for k, v in self.switch_ewma.items()}}, f)
            os.replace(tmp, self.a.state_file)
        except OSError as e:
            print("vlm-gate: state not saved: %s" % e, file=sys.stderr, flush=True)

    # ---- derived bounds -------------------------------------------------
    @property
    def lease_pending(self):
        return time.monotonic() < self.pending_until

    def look_s(self, deadline=None):
        for k in ("prod", "any"):
            if self.look[k]:
                return pct(self.look[k], LOOK_Q)
        return (deadline or self.a.rung_timeout) / 2.0

    def prod_bound(self, deadline=None, resident=None):
        d = deadline or self.a.rung_timeout
        extra = self.switch_cost(resident) if resident and self.resident and resident != self.resident else 0.0
        return max(0.0, d - self.look_s(d) - extra)

    def drain_s(self):
        # one rung timeout past the point where a hung in-flight request is cut (upstream = 2 x rung timeout)
        return (TIMEOUT_FACTOR + 1) * self.a.rung_timeout

    def age_s(self):
        return max(0.001, min(AGE_CAP, AGE_FACTOR * self.look_s()))

    def switch_cost(self, resident=None, frm=None):
        key = resident or self.resident
        if is_soft(frm or self.resident, key):
            return 0.0
        if not key:
            return SWITCH_BOOT
        hit = self.switch_ewma.get(key)
        if hit is not None:
            return hit
        # Same Ollama model, another @num_ctx, while a different model is resident (not is_soft).
        # The load was already measured. SWITCH_BOOT here is never recorded: the prod bound refuses
        # the switch, so the new ctx stays unmeasured and every later look is refused the same way.
        if key.startswith("ollama/"):
            model = resident_model(key)
            sib = [v for k, v in self.switch_ewma.items()
                   if k.startswith("ollama/") and resident_model(k) == model]
            if sib:
                return min(sib)
        # [#4142] never switched INTO (e.g. the resident the gate booted on): any measured switch beats the boot guess,
        # else prod is refused onto it for good and the cost is never measured
        if self.switch_ewma and any(b == key or (b.startswith('ollama/') and key.startswith('ollama/')
                                                  and resident_model(b) == resident_model(key)) for b in self.been):
            return max(self.switch_ewma.values())
        return SWITCH_BOOT

    def quantum_for(self, resident):
        return max(10 * self.switch_cost(resident), self.look_s())

    def note_resident(self, resident):
        if resident == self.resident:
            return
        self.been.add(resident)
        self.resident = resident
        self.quantum_left = self.quantum_for(resident)

    def pick(self, now, ws=None):
        """Prod preempts at a boundary. Agent preempts research. Otherwise stay on the resident until its quantum is spent."""
        ws = self.waiters if ws is None else ws
        prod = [w for w in ws if w.prio == 0]
        if prod:
            return min(prod, key=lambda w: (w.arrival, w.seq))
        agent = [w for w in ws if w.prio < 1]
        if agent:
            return min(agent, key=lambda w: (w.arrival, w.seq))
        if self.resident and self.quantum_left > 0:
            same = [w for w in ws if w.resident == self.resident]
            if same:
                return min(same, key=lambda w: (self.eff(w, now), w.arrival, w.seq))
        return min(ws, key=lambda w: (self.eff(w, now), w.arrival, w.seq))

    # ---- research admission (#3941) ------------------------------------------
    def note_look(self, lane, resident, dt):
        self.look["any"].append(dt)
        if lane == "prod":
            self.look["prod"].append(dt)
            self.prod_last = time.monotonic()
            self.prod_resident = resident
        else:
            self.rlook.setdefault(resident, deque(maxlen=20)).append(dt)

    def prod_live(self, now):
        return (any(w.lane == "prod" for w in self.waiters) or (self.busy is not None and self.busy[0] == "prod")
                or (self.prod_last is not None and now - self.prod_last < self.a.prod_live_seconds))

    def prod_idle(self, now):
        """[#4144] No prod request waiting or running and none seen for --prod-idle-seconds: a drain tick that is still
        sending looks keeps this False however far away the NEXT tick is."""
        if any(w.lane == "prod" for w in self.waiters) or (self.busy is not None and self.busy[0] == "prod"):
            return False
        last = max([t for t in (self.prod_last, self.prod_seen) if t is not None], default=None)
        return last is None or now - last >= self.a.prod_idle_seconds

    def expected_service(self, resident):
        """p95 of the resident's research looks; under BOOT_SAMPLES the measured lane look x BOOT_FACTOR; else unknown."""
        s = self.rlook.get(resident)
        if s and len(s) >= BOOT_SAMPLES:
            return pct(s, LOOK_Q)
        shares = self.shares_prod(resident)
        if not s and not shares:        # [#4115] never measured and not prod's own serving+model: unknown
            return None
        for k in ("prod", "any"):
            if self.look[k]:
                boot = pct(self.look[k], LOOK_Q) * BOOT_FACTOR
                return boot if shares else max(boot, max(s))
        return None

    def shares_prod(self, resident):
        """Prod's own serving and model (a soft switch away): the prod-look bootstrap is a fair estimate only there."""
        pr = self.prod_resident
        return bool(pr and (pr == resident or (pr.startswith("ollama/") and resident.startswith("ollama/")
                                                and resident_model(pr) == resident_model(resident))))

    def note_next_at(self, hd):
        """[#3976] X-Prod-Next-At: epoch seconds of prod's next tick. Anything not a positive finite number is ignored."""
        try:
            v = float(hd.get("x-prod-next-at", ""))
        except ValueError:
            return
        if math.isfinite(v) and v > 0:
            self.prod_next_at = v
            if v - time.time() <= self.prod_bound(self.prod_deadline):      # [#4142] imminent (a drain starting): a burst, as if prod just looked
                self.prod_last = time.monotonic()

    def tick_pending(self, now, wall):
        """[#4167] The announced tick has passed but prod has not looked since: it is late, not gone. For --prod-idle-seconds
        after it, no research starts (a window admitted in that gap runs into prod's first look)."""
        late = wall - self.prod_next_at
        last = max([t for t in (self.prod_last, self.prod_seen) if t is not None], default=None)
        return late < self.a.prod_idle_seconds and (last is None or now - last > late)

    def admitted(self, w, now):
        """Prod always. A research job while prod is live only when its expected service fits the prod wait bound;
        with a future prod tick announced (#3976) it must end, switch back included, a prod bound before that tick,
        and a resident that does not fit VRAM is never admitted."""
        if w.lane == "operator":        # [#4565] no idle wait, no research fit; only the fitsVram veto while prod is live
            return self.fits.get(w.resident) is not False or not self.prod_live(now)
        if w.lane == "agent":           # [#1] priority 0.5: runs on current resident or switches llama/* when prod is not waiting/running
            if self.fits.get(w.resident) is False and self.prod_live(now):
                return False
            if runs_on_current(self, w.resident):
                return True
            if not w.resident.startswith("llama/"):
                return not self.prod_live(now)
            if self.backoff_until.get(w.resident, 0) > now:
                return False
            prod_active = any(x.lane == "prod" for x in self.waiters) or (self.busy is not None and self.busy[0] == "prod")
            return not prod_active
        if w.prio == 0:
            return True
        if not self.prod_idle(now):     # [#4144] prod is active NOW: the announced tick never overrides that
            if not getattr(w, "deferred", False):
                w.deferred = True
                self.deferred += 1
            return False
        wall = time.time()
        bound = self.prod_bound(self.prod_deadline)
        announced = self.prod_next_at is not None and (self.prod_next_at > wall or self.tick_pending(now, wall))
        burst = self.prod_last is not None and now - self.prod_last < bound     # [#4142] inside a drain: the next look is imminent
        if not (announced or self.prod_live(now)):
            return True
        exp = self.expected_service(w.resident)
        if exp is None and announced:       # [#4115] unmeasured: only with a future tick far enough away for a conservative guess
            exp = UNMEASURED_SERVICE
        back = 0.0      # a prod look also waits for the reload of prod's own model after this job
        if self.prod_resident and w.resident != self.prod_resident:
            back = self.switch_cost(self.prod_resident, frm=w.resident)
        fwd = 0.0
        if self.resident and w.resident != self.resident:     # [#4142] and for the switch TO this job's resident
            fwd = self.switch_cost(w.resident, frm=self.resident)
            back += fwd
        if exp is not None and self.fits.get(w.resident) is not False and not (burst and fwd > 0):    # a burst never pays a switch
            tick_ok = not announced or wall + exp + back <= self.prod_next_at - bound
            now_ok = announced and not burst or exp + back <= bound     # a burst: the announced far tick does not cover it
            if tick_ok and now_ok:
                return True
        if not getattr(w, "deferred", False):
            w.deferred = True
            self.deferred += 1
        return False

    def arm_admit(self, now):
        """Nothing admitted: wake when prod has been quiet for the live period (a prod finish pumps by itself)."""
        if self.admit_timer:
            self.admit_timer.cancel()
            self.admit_timer = None
        wake = []       # the announced tick passing, the live window or the idle period ending: whichever comes first
        last = max([t for t in (self.prod_last, self.prod_seen) if t is not None], default=None)
        if last is not None and last + self.a.prod_idle_seconds - now > 0:
            wake.append(last + self.a.prod_idle_seconds - now)
        if self.prod_next_at is not None and self.prod_next_at > time.time():
            wake.append(self.prod_next_at - time.time())
        elif self.prod_next_at is not None and self.tick_pending(now, time.time()):      # [#4167] the late-tick grace ending
            wake.append(self.prod_next_at + self.a.prod_idle_seconds - time.time())
        if self.prod_last is not None and self.prod_last + self.a.prod_live_seconds - now > 0:
            wake.append(self.prod_last + self.a.prod_live_seconds - now)
        if self.prod_last is not None and now - self.prod_last < self.prod_bound(self.prod_deadline):     # [#4142] the burst window ending
            wake.append(self.prod_last + self.prod_bound(self.prod_deadline) - now)
        if wake:
            self.admit_timer = asyncio.get_running_loop().call_later(min(wake) + 0.01, self.pump)

    async def switch_to(self, resident):
        if resident == self.resident:
            if not resident.startswith("llama/") or await self.llama_healthy(resident):
                return
            old = "ollama/"
        elif self.resident is None:
            if not resident.startswith("llama/") or await self.llama_healthy(resident):
                self.note_resident(resident)
                return
            old = "ollama/"
        elif is_soft(self.resident, resident):     # [#3789] no unload, no switch-cmd, no quantum reset
            self.resident = resident
            self.soft_switches += 1
            return
        else:
            old = self.resident
        until = self.backoff_until.get(resident, 0.0)
        if time.monotonic() < until:        # [#4115] no retry storm: a resident whose start failed is not tried again yet
            self.switch_error = "%s is backed off for %d s after a failed start" % (resident, math.ceil(until - time.monotonic()))
            return False
        t0 = time.monotonic()
        if old.startswith("ollama/") or resident.startswith("ollama/"):
            await asyncio.wait_for(unload_models(self), self.drain_s())
        llama = resident.startswith("llama/")
        unit = "llama-vlm@" + resident.split("/", 1)[1] if llama else ""
        if llama and old.startswith("ollama/") and not await self.wait_vram_free():
            return self.fail_switch(resident, old, "VRAM still held after %d s (Ollama /api/ps or nvidia-smi); %s not started" % (
                self.drain_s(), unit))
        cmd = getattr(self.a, "switch_cmd", "") or ""
        if cmd:
            proc = await asyncio.create_subprocess_exec(cmd, old, resident)
            await asyncio.wait_for(proc.wait(), self.drain_s())
        if resident.startswith("ollama/"):
            await self.prewarm(resident)     # [#3976] Ollama loads here, inside the switch, never inside a request
        sc = getattr(self.a, "systemctl", "") or ""
        if sc and llama:
            proc = await asyncio.create_subprocess_exec(sc, "start", unit)
            rc = await asyncio.wait_for(proc.wait(), self.drain_s())
            if rc != 0:
                return await self.fail_llama(resident, old, "%s failed to start (systemctl rc %s; a cudaMalloc OOM while "
                                             "loading the projector is the known cause)" % (unit, rc))
        if llama and not await self.wait_llama_ready(resident):     # [#4134] llama-server loads ~25 s after the unit starts
            return await self.fail_llama(resident, old, "%s not ready (GET /health != 200) within --llama-ready-timeout %d s" % (
                unit, self.a.llama_ready_timeout))
        dt = time.monotonic() - t0
        prev = self.switch_ewma.get(resident)
        self.switch_ewma[resident] = dt if prev is None else (0.3 * dt + 0.7 * prev)  # EWMA α 0.3 (#3744)
        self.switches += 1
        self.switch_seconds += dt
        self.quantum_spent = 0.0
        self.resident = resident
        self.quantum_left = self.quantum_for(resident)
        self.save_state()
        return True

    def fail_switch(self, resident, old, why):
        """[#4115] Count, back the resident off, keep the old resident. Returns False for switch_to."""
        self.switch_failed[resident] = self.switch_failed.get(resident, 0) + 1
        self.backoff_until[resident] = time.monotonic() + self.a.failed_switch_backoff
        self.switch_error = "switch to %s failed: %s" % (resident, why)
        print("vlm-gate: " + self.switch_error, file=sys.stderr, flush=True)
        return False

    async def wait_llama_ready(self, resident):
        end = time.monotonic() + self.a.llama_ready_timeout
        while not await self.llama_healthy(resident):
            if time.monotonic() >= end:
                return False
            await asyncio.sleep(1.0)
        return True

    async def fail_llama(self, resident, old, why):
        """[#4134] Stop the llama unit that is not serving (systemctl and/or switch-cmd NEW=prod resident), then fail_switch_back."""
        unit = "llama-vlm@" + resident.split("/", 1)[1]
        pr = self.prod_resident
        back = pr if pr and pr.startswith("ollama/") else (old if old.startswith("ollama/") else None)
        try:
            sc = getattr(self.a, "systemctl", "") or ""
            if sc:
                await (await asyncio.create_subprocess_exec(sc, "stop", unit)).wait()
            cmd = getattr(self.a, "switch_cmd", "") or ""
            if cmd:
                proc = await asyncio.create_subprocess_exec(cmd, resident, back or "ollama/")
                await asyncio.wait_for(proc.wait(), self.drain_s())
        except Exception as e:
            print("vlm-gate: stop of %s failed: %s" % (unit, type(e).__name__), file=sys.stderr, flush=True)
        return await self.fail_switch_back(resident, old, why)

    async def fail_switch_back(self, resident, old, why):
        """A llama unit that did not start: back off, then reload the prod resident (the switch unloaded Ollama)."""
        self.fail_switch(resident, old, why)
        pr = self.prod_resident
        back = pr if pr and pr.startswith("ollama/") else (old if old.startswith("ollama/") else None)
        if back:
            await self.prewarm(back)
        self.resident = back
        self.quantum_left = self.quantum_for(back) if back else 0.0
        return False

    async def ollama_loaded(self):
        try:
            status, payload = await fetch_upstream(self, "GET", "/api/ps", b"", 5)
            return [m.get("name") for m in json.loads(payload).get("models", [])]
        except Exception:
            return []       # Ollama unreachable holds no VRAM

    async def vram_used_mib(self):
        cmd = getattr(self.a, "nvidia_smi", "") or ""
        if not cmd:
            return None
        try:
            p = await asyncio.create_subprocess_exec(cmd, "--query-gpu=memory.used", "--format=csv,noheader,nounits",
                                                     stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL)
            out, _ = await asyncio.wait_for(p.communicate(), 10)
            return max(int(x) for x in out.split()) if p.returncode == 0 else None
        except Exception:
            return None     # no nvidia-smi here: the /api/ps check alone decides

    async def wait_vram_free(self):
        """[#4115] Ollama frees VRAM after it acknowledged keep_alive 0: wait until /api/ps lists nothing and, when
        nvidia-smi answers, used VRAM <= --vram-free-mib. Bounded by drain_s; False on timeout."""
        end = time.monotonic() + self.drain_s()
        while True:
            loaded = await self.ollama_loaded()
            used = None if loaded else await self.vram_used_mib()
            if not loaded and (used is None or used <= self.a.vram_free_mib):
                return True
            if time.monotonic() >= end:
                return False
            for n in loaded:        # a model still listed is unloaded again (idempotent)
                try:
                    await fetch_upstream(self, "POST", "/api/generate", json.dumps({"model": n, "keep_alive": 0}).encode(), 5)
                except Exception:
                    pass
            await asyncio.sleep(VRAM_POLL)

    async def prewarm(self, resident):
        """[#3976] Load the new Ollama resident now: empty prompt, keep_alive -1. Best effort; the caller times it."""
        body = {"model": resident_model(resident)[len("ollama/"):], "prompt": "", "keep_alive": -1}
        if "@" in resident:
            body["options"] = {"num_ctx": int(resident.split("@", 1)[1])}
        try:
            await fetch_upstream(self, "POST", "/api/generate", json.dumps(body).encode(), self.drain_s())
        except Exception as e:
            print("vlm-gate: pre-warm of %s failed: %s" % (resident, type(e).__name__), file=sys.stderr, flush=True)

    async def llama_healthy(self, resident="llama/S1"):
        host, port = upstream_of(self, resident)
        try:
            r, wr = await asyncio.wait_for(asyncio.open_connection(host, port), 2)
            wr.write(b"GET /health HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n")
            raw = await asyncio.wait_for(r.read(128), 2)
            wr.close()
            return b" 200 " in raw[:40]
        except Exception:
            return False

    def by_resident(self):
        keys = set(w.resident for w in self.waiters) | set(self.rlook) | set(self.fits)
        if self.resident:
            keys.add(self.resident)
        out = {}
        for key in sorted(keys):
            depth = sum(1 for w in self.waiters if w.resident == key)
            exp = self.expected_service(key)
            out[key] = {"depth": depth, "etaSeconds": round(depth * self.look_s(), 3),
                        "expectedServiceSeconds": None if exp is None else round(exp, 3), "fitsVram": self.fits.get(key)}
        return out

    def lease_ttl(self, requested=None):
        if requested:
            return min(self.a.lease_cap, requested)
        return min(self.a.lease_cap, max(self.a.lease_bootstrap, 1.5 * self.longest_lease))

    # ---- scheduling -----------------------------------------------------
    def eff(self, w, now):
        floor = 0 if w.prio == 0 else (w.prio if w.prio < 1 else 1)   # aging never lifts agent/study/batch to prod's level
        return max(floor, w.prio - int((now - w.arrival) / self.age_s()))

    def order(self, now):
        return sorted(self.waiters, key=lambda w: (self.eff(w, now), w.arrival, w.seq))

    def lease_live(self):
        """Pure query: drops an expired lease (not counted toward longest_lease) and never calls pump()."""
        if self.lease and time.monotonic() >= self.lease["expires"]:
            self.lease = None
        return self.lease is not None

    def arm_timer(self):
        if self.timer:
            self.timer.cancel()
        self.timer = asyncio.get_running_loop().call_later(
            max(0.0, self.lease["expires"] - time.monotonic()) + 0.01, self.on_timer)

    def on_timer(self):
        self.timer = None
        if self.lease_live():                  # renewed meanwhile (or the clock ran early): wait again
            return self.arm_timer()
        self.pump()

    def release(self):
        """DELETE: the only lease end whose length feeds the next TTL (an expired lease is a forgotten one)."""
        held = time.monotonic() - self.lease["start"]
        if held > self.longest_lease:
            self.longest_lease = held
            self.save_state()
        self.lease = None
        if self.timer:
            self.timer.cancel()
            self.timer = None
        self.pump()

    def announce_prewarm(self, resident):
        """[#4142] The drain announce names prod's resident: switch to it ourselves once nothing is in flight."""
        if resident and resident != self.resident and not is_soft(self.resident, resident):
            self.prewarm_to = resident
            self.prewarming = True
        self.pump()

    async def run_prewarm(self, resident):
        try:
            await self.switch_to(resident)
        finally:
            self.prewarming = False
            self.busy = None
            self.pump()

    def pump(self):
        # non-reentrant: nothing in this guard calls pump(), so one call grants at most one waiter
        if self.prewarm_to and not (self.busy or self.lease_pending or self.lease_live()):
            to, self.prewarm_to = self.prewarm_to, None
            self.busy = ("prod", time.monotonic())
            asyncio.ensure_future(self.run_prewarm(to))
            return
        if self.busy or self.lease_pending or self.lease_live() or not self.waiters:
            return
        now = time.monotonic()
        ok = [w for w in self.waiters if self.admitted(w, now)]
        if not ok:
            return self.arm_admit(now)
        w = self.pick(now, ok)
        self.waiters.remove(w)
        w.granted = True
        self.busy = (w.lane, now)
        self.waits[w.lane].append(now - w.arrival)
        if w.req is not None:
            w.req["state"] = "running"
            w.req["startedAt"] = round(time.time(), 3)
            w.req["_start_mono"] = now
            w.req["waitSeconds"] = round(now - w.arrival, 3)
            self.active_req = w.req
        if not w.fut.done():
            w.fut.set_result(now - w.arrival)

    def record_req(self, rec):
        if rec is None:
            return
        self.recent_reqs.append(public_req(rec))

    def requests_snapshot(self):
        now = time.monotonic()
        d = {l: sum(1 for w in self.waiters if w.lane == l) for l in LANES}
        inf = None
        if self.active_req is not None:
            sm = self.active_req.get("_start_mono")
            inf = public_req(self.active_req, {"ageSeconds": round(max(0.0, now - sm), 3) if sm is not None else 0.0})
        pending = []
        for idx, w in enumerate(self.order(now), 1):
            if w.req is not None:
                pending.append(public_req(w.req, {"position": idx, "waitSeconds": round(max(0.0, now - w.arrival), 3)}))
        return {
            "resident": self.resident,
            "depth": d,
            "byResident": self.by_resident(),
            "inFlight": inf,
            "pending": pending,
            "recent": list(reversed(self.recent_reqs)),
        }

    def prod_retry(self, ra, deadline, resident):
        """[#4144] A prod client is never told to come back later than its own wait bound (whole seconds, >= 1)."""
        return min(ra, max(1, int(self.prod_bound(deadline, resident))))

    def retry_after(self):
        if self.lease_live():
            return max(1, math.ceil(self.lease["expires"] - time.monotonic()))
        if self.lease_pending:
            return max(1, math.ceil(self.pending_until - time.monotonic()))
        return max(1, math.ceil(self.look_s() * (len(self.waiters) + (1 if self.busy else 0) + 1)))

    def snapshot(self):
        now = time.monotonic()
        d = {l: sum(1 for w in self.waiters if w.lane == l) for l in LANES}
        cap = jobs_cap(self)
        active = max(
            sum(1 for j in self.jobs.values() if j["state"] in ("queued", "running")),
            len(self.waiters) + (1 if self.busy else 0),
        )
        throttle_ratio = 0.80
        throttle_at = (cap * 4 + 4) // 5 if cap > 0 else 0
        lease = None
        if self.lease_live():   # never the lease id: only its creator may renew or release it
            lease = {"remainingSeconds": round(self.lease["expires"] - now, 2), "heldSeconds": round(now - self.lease["start"], 2)}
        return {"depth": d, "inFlight": ({"lane": self.busy[0], "ageSeconds": round(now - self.busy[1], 3)}
                if self.busy else None),
                "activeJobs": active, "jobsCap": cap,
                "queueFillRatio": round(active / cap, 4) if cap > 0 else 1.0,
                "throttleRatio": throttle_ratio,
                "throttled": cap > 0 and active >= throttle_at,
                "waitSeconds": {l: {"p50": pct(self.waits[l], .5), "p95": pct(self.waits[l], .95),
                                    "n": len(self.waits[l])} for l in LANES},
                "lease": lease, "leasePending": self.lease_pending,
                "prodNextAt": self.prod_next_at, "prewarming": self.prewarming,
                "resident": self.resident, "residentModel": resident_model(self.resident), "byResident": self.by_resident(), "depthByResident": self.by_resident(),
                "switchSeconds": round(self.switch_cost(), 3), "quantumSeconds": round(self.quantum_left, 3),
                "quantumSpentSeconds": round(self.quantum_spent, 3),
                "derived": {"lookSeconds": round(self.look_s(), 3), "prodWaitBoundSeconds": round(self.prod_bound(), 3),
                            "agingSeconds": round(self.age_s(), 3), "leaseTtlSeconds": round(self.lease_ttl(), 3),
                            "longestLeaseSeconds": round(self.longest_lease, 3), "drainSeconds": round(self.drain_s(), 3)}}

    def metrics(self):
        s, out = self.snapshot(), []
        for l, n in s["depth"].items():
            out.append('vlm_gate_queue_depth{lane="%s"} %d' % (l, n))
        for l, w in s["waitSeconds"].items():
            for q in ("p50", "p95"):
                if w[q] is not None:
                    out.append('vlm_gate_wait_seconds{lane="%s",quantile="%s"} %s' % (l, q, w[q]))
        out.append('vlm_gate_in_flight %d' % (1 if s["inFlight"] else 0))
        out.append('vlm_gate_jobs_cap %d' % s["jobsCap"])
        out.append('vlm_gate_throttled %d' % (1 if s["throttled"] else 0))
        out.append('vlm_gate_lease_active %d' % (1 if s["lease"] else 0))
        out.append('vlm_gate_resident{key="%s"} %d' % (self.resident or "none", 1 if self.resident else 0))
        out.append("vlm_gate_switches_total %d" % self.switches)
        out.append("vlm_gate_soft_switches_total %d" % self.soft_switches)
        for key, n in sorted(self.switch_failed.items()):
            out.append('vlm_gate_switch_failed_total{resident="%s"} %d' % (key, n))
        out.append("vlm_gate_research_deferred_total %d" % self.deferred)
        out.append("vlm_gate_switch_seconds %s" % round(self.switch_seconds, 3))
        for state in ("queued", "running", "done", "failed"):
            n = sum(1 for j in self.jobs.values() if j["state"] == state)
            out.append('vlm_gate_jobs{state="%s"} %d' % (state, n))
        return "\n".join(out) + "\n"


REASONS = {200: "OK", 202: "Accepted", 400: "Bad Request", 404: "Not Found", 409: "Conflict", 410: "Gone",
           411: "Length Required", 413: "Payload Too Large", 429: "Too Many Requests", 502: "Bad Gateway",
           503: "Service Unavailable", 504: "Gateway Timeout"}


async def reply(w, code, body, ctype="application/json", extra=None):
    data = body if isinstance(body, bytes) else (json.dumps(body) if not isinstance(body, str) else body).encode()
    head = "HTTP/1.1 %d %s\r\nContent-Type: %s\r\nContent-Length: %d\r\nConnection: close\r\n" % (
        code, REASONS.get(code, "Error"), ctype, len(data))
    for k, v in (extra or {}).items():
        head += "%s: %s\r\n" % (k, v)
    w.write(head.encode() + b"\r\n" + data)
    try:
        await w.drain()
    except Exception:
        pass


def jobs_cap(g):
    return getattr(g.a, "jobs_cap", 500)


def job_ttl(g):
    return getattr(g.a, "job_ttl", 86400.0)


def jobs_dir(g):
    return os.path.join(os.path.dirname(g.a.state_file), "jobs")


def load_jobs(g):
    """Reload persisted jobs at start (#3761). Expired ones are deleted. A job that was queued or running when the
    gate died is marked failed, not re-queued: the file holds no request body, and a re-run would repeat GPU work
    nobody is waiting on; the failed record tells the poller to resubmit."""
    jobs, directory = {}, jobs_dir(g)
    try:
        names = os.listdir(directory)
    except OSError:
        return jobs
    for name in names:
        path = os.path.join(directory, name)
        try:
            if not name.endswith(".json"):
                continue
            with open(path) as f:
                job = json.load(f)
            if time.time() - job["created"] > job_ttl(g):
                os.remove(path)
                continue
            if job["state"] in ("queued", "running"):
                job.update(state="failed", upstreamStatus=None, error="gate restarted while the job was %s" % job["state"])
                save_job(g, job)
                publish_job(g, job)
            jobs[job["id"]] = job
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return jobs


def save_job(g, job):
    try:
        directory = jobs_dir(g)
        os.makedirs(directory, exist_ok=True)
        pub = {k: job[k] for k in ("id", "state", "resident", "status", "created")}
        for k in ("upstreamStatus", "error", "lane", "correlation"):
            if k in job and job[k] is not None:
                pub[k] = job[k]
        result = job.get("result")
        if isinstance(result, bytes):
            pub["result"] = result.decode("utf-8", "replace")
        tmp = os.path.join(directory, job["id"] + ".json.tmp")
        with open(tmp, "w") as f:
            json.dump(pub, f)
        os.replace(tmp, os.path.join(directory, job["id"] + ".json"))
    except OSError as e:
        print("vlm-gate: job not saved: %s" % e, file=sys.stderr, flush=True)


def dechunk(payload):
    """Join a Transfer-Encoding: chunked body. Ollama frames /api/generate this way; the size line is not JSON."""
    out = bytearray()
    i = 0
    while i < len(payload):
        nl = payload.find(b"\r\n", i)
        if nl < 0:
            break
        size = payload[i:nl].split(b";", 1)[0].strip()
        try:
            n = int(size, 16)
        except ValueError:
            break
        i = nl + 2
        if n == 0:
            break
        out += payload[i:i + n]
        i += n + 2
    return bytes(out)


def http_status_and_body(raw):
    head, _, payload = raw.partition(b"\r\n\r\n")
    status = int(head.split()[1]) if head else 502
    te = b""
    for line in head.split(b"\r\n")[1:]:
        if line.lower().startswith(b"transfer-encoding:"):
            te = line.split(b":", 1)[1]
    if b"chunked" in te.lower():
        payload = dechunk(payload)
    return status, payload


async def fetch_upstream(g, method, path, body, timeout, host=None, port=None):
    """One buffered upstream call. Default Ollama (/api/ps, unload, pre-warm); a job passes its resident's upstream [#4120]."""
    host = host or g.a.upstream_host
    port = g.a.upstream_port if port is None else port
    ur, uw = await asyncio.wait_for(asyncio.open_connection(host, port), timeout)
    try:
        data = body or b""
        ctype = "Content-Type: application/json\r\n" if data else ""
        head = "%s %s HTTP/1.1\r\nHost: %s:%d\r\n%sConnection: close\r\nContent-Length: %d\r\n\r\n" % (
            method, path, host, port, ctype, len(data))
        uw.write(head.encode() + data)
        await asyncio.wait_for(uw.drain(), timeout)
        raw = await asyncio.wait_for(ur.read(), timeout)
    finally:
        uw.close()
    return http_status_and_body(raw)


async def read_fits(g, resident):
    """[#3941] After a request to an Ollama resident: /api/ps says whether the loaded model sits fully in VRAM."""
    if not str(resident).startswith("ollama/"):
        return
    name = resident_model(resident)[len("ollama/"):]
    try:
        status, payload = await fetch_upstream(g, "GET", "/api/ps", b"", 2)
        for m in json.loads(payload).get("models", []):
            size, vram = m.get("size"), m.get("size_vram")
            if m.get("name") == name and isinstance(size, int) and isinstance(vram, int) and size > 0:
                g.fits[resident] = vram >= size
    except Exception:
        pass


def spawn_fits(g, resident):
    """Off the slot: the next request must not wait behind a /api/ps read."""
    t = asyncio.ensure_future(read_fits(g, resident))
    g.tasks.add(t)
    t.add_done_callback(g.tasks.discard)


async def run_job(g, wt, job):
    try:
        await wt.fut
    except asyncio.CancelledError:
        return
    job["state"] = "running"
    save_job(g, job)
    publish_job(g, job)
    req = getattr(wt, "req", None)
    t_run = time.monotonic()
    try:
        if wt.lane == "operator" and not runs_on_current(g, wt.resident):   # the resident moved while it waited
            raise SwitchFailed(OPERATOR_RESIDENT)
        if await g.switch_to(wt.resident) is False:
            raise SwitchFailed(g.switch_error)
        t0 = time.monotonic()   # [#4142] the look excludes the switch (admission and prod's bound add it themselves)
        body = pin_keepalive(job["body"])[0] if str(wt.resident).startswith("ollama/") else job["body"]
        host, port = upstream_of(g, wt.resident)   # [#4120] llama/* jobs go to llama-server, never Ollama
        status, payload = await fetch_upstream(g, "POST", job["path"], body, TIMEOUT_FACTOR * g.a.rung_timeout, host, port)
        job["status"] = status
        job["result"] = payload
        job["state"] = "done" if 200 <= status < 300 else "failed"
        if job["state"] == "failed":
            why = payload[:300].decode("utf-8", "replace") if status == 400 and payload else ""   # [#3975] 400s say why
            job.update(upstreamStatus=status, error="upstream answered %d%s" % (status, ": " + why if why else ""))
        else:
            g.note_look(wt.lane, wt.resident, time.monotonic() - t0)
            spawn_fits(g, wt.resident)
    except SwitchFailed as e:
        job.update(state="failed", status=502, result=b'{"error":"switch failed"}', upstreamStatus=None, error=str(e))
    except Exception as e:
        await refused_llama(g, wt.resident, e)
        job.update(state="failed", status=502, result=b'{"error":"upstream"}', upstreamStatus=None,
                   error="upstream unreachable: %s" % (type(e).__name__,))
    finally:
        if req is not None:
            resp, trunc = parse_captured_response(job.get("result"))
            req.update(state=job["state"], status=job.get("status"), error=job.get("error"),
                       finishedAt=round(time.time(), 3), durationSeconds=round(time.monotonic() - t_run, 3),
                       response=resp, responseTruncated=trunc)
            g.record_req(req)
            if g.active_req is req:
                g.active_req = None
        save_job(g, job)
        publish_job(g, job)
        g.busy = None
        g.pump()


OPERATOR_RESIDENT = "operator lane runs on the current resident only"


def runs_on_current(g, resident):
    return not g.resident or resident == g.resident or is_soft(g.resident, resident)


def job_answer(job):
    try:
        return json.loads(job["result"]) if job.get("result") else {"jobId": job["id"]}
    except (ValueError, TypeError):
        return {"jobId": job["id"], "status": job.get("status")}


def events_file(g):
    return os.path.join(os.path.dirname(g.a.state_file), "events.jsonl")


def ring_cap():
    """Production keeps the larger of 24h and 10000 events. VLM_GATE_EVENT_RING is a hard cap so a test can evict."""
    raw = os.environ.get("VLM_GATE_EVENT_RING")
    if raw:
        try:
            n = int(raw)
            if n >= 1:
                return n, True
        except ValueError:
            pass
    return 10000, False


def trim_ring(events):
    # ponytail: union of the two floors grows with a full day of events. Hard cap is the test seam; a size limit
    # on the production union is the upgrade if a day of events stops fitting on the mag02 disk.
    cap, hard = ring_cap()
    if hard:
        return events[-cap:]
    cutoff = time.time() - 86400.0
    keep = {e["seq"] for e in events if e.get("t", 0) >= cutoff}
    keep.update(e["seq"] for e in events[-cap:])
    return [e for e in events if e["seq"] in keep]


def load_ring(g):
    events = []
    try:
        with open(events_file(g)) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    events.append(json.loads(line))
                except ValueError:
                    continue
    except OSError:
        events = []
    g.ring = trim_ring(events)
    g.event_seq = max((e["seq"] for e in g.ring), default=0)


def save_ring(g):
    try:
        path = events_file(g)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            for ev in g.ring:
                f.write(json.dumps(ev, separators=(",", ":")) + "\n")
        os.replace(tmp, path)
    except OSError as e:
        print("vlm-gate: events not saved: %s" % e, file=sys.stderr, flush=True)


def publish_job(g, job):
    """One SSE job event per state change. Listeners are queues on this loop; no lock, no DB."""
    g.event_seq += 1
    data = {"jobId": job["id"], "state": job["state"], "lane": job.get("lane"), "resident": job.get("resident")}
    if job.get("correlation"):
        data["correlation"] = job["correlation"]
    if job["state"] == "done":
        data["answer"] = job_answer(job)
    if job["state"] in ("failed", "cancelled") and job.get("error"):
        data["error"] = job["error"]
    ev = {"seq": g.event_seq, "t": time.time(), "event": "job", "data": data}
    print("vlm-gate: job %s %s lane %s" % (job["id"], job["state"], job.get("lane")), file=sys.stderr, flush=True)
    g.ring.append(ev)
    g.ring = trim_ring(g.ring)
    save_ring(g)
    for q in list(g.listeners):
        q.put_nowait(ev)


def sse_frame(ev):
    return ("id: %s\nevent: %s\ndata: %s\n\n" % (ev["seq"], ev["event"], json.dumps(ev["data"], separators=(",", ":")))).encode()


def ring_too_old(ring, last):
    try:
        n = int(last)
    except (TypeError, ValueError):
        return True
    if not ring:
        return True
    return n < ring[0]["seq"]


async def stream_events(g, r, w, hd):
    """GET /events. Replay seq > Last-Event-ID, or `event: reset` when that id has fallen out of the ring."""
    q = asyncio.Queue()
    g.listeners.append(q)
    try:
        print("vlm-gate: events client connected", file=sys.stderr, flush=True)
        w.write(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: keep-alive\r\n\r\n")
        sent = set()
        last = hd.get("last-event-id")
        if last is not None:
            if ring_too_old(g.ring, last):
                w.write(b"event: reset\ndata: {}\n\n")
            else:
                n = int(last)
                for ev in g.ring:
                    if ev["seq"] > n:
                        w.write(sse_frame(ev))
                        sent.add(ev["seq"])
        await w.drain()
        disc = asyncio.ensure_future(r.read(1))
        while not disc.done():
            get = asyncio.ensure_future(q.get())
            done, _ = await asyncio.wait({get, disc}, timeout=15, return_when=asyncio.FIRST_COMPLETED)
            if get in done and not get.cancelled() and get.exception() is None:
                ev = get.result()
                if ev["seq"] not in sent:
                    sent.add(ev["seq"])
                    w.write(sse_frame(ev))
                    await w.drain()
            else:
                get.cancel()
            if disc in done:
                break
            if get not in done:
                w.write(b": hb\n\n")
                await w.drain()
    except Exception:
        pass
    finally:
        if q in g.listeners:
            g.listeners.remove(q)


async def receive_event(g, body, w):
    """POST /events. mag02 receives one gate job event and answers on the SSE stream."""
    try:
        req = json.loads(body) if body else {}
    except (ValueError, TypeError):
        return await reply(w, 400, {"error": "malformed event"})
    if not isinstance(req, dict) or not isinstance(req.get("body"), dict):
        return await reply(w, 400, {"error": "event needs an object body"})
    lane, serving = req.get("lane"), req.get("serving") or "ollama"
    if lane not in LANES or serving not in SERVINGS:
        return await reply(w, 404, {"error": "not found"})
    hd = {}
    if req.get("correlation"):
        hd["x-correlation"] = str(req["correlation"])
    return await submit_job(g, lane, serving, json.dumps(req["body"]).encode(), hd, w)


async def submit_job(g, lane, serving, body, hd, w):
    if lane == "prod":
        return await reply(w, 404, {"error": "prod stays synchronous"})
    active = sum(1 for j in g.jobs.values() if j["state"] in ("queued", "running"))
    if active >= jobs_cap(g):
        return await reply(w, 429, {"error": "jobs cap", "retryAfter": 1}, extra={"Retry-After": "1"})
    resized = []
    if serving == "ollama":
        try:
            body, resized = pin_keepalive(body)
        except ImageGateError as e:
            return await reply(w, 400, e.body)
    resident = resident_key(serving, model_of(body), num_ctx_of(body))
    if lane == "operator":      # [#4565] current resident only (a ctx-only soft switch is no model switch); bounded depth
        if not runs_on_current(g, resident):
            return await reply(w, 409, {"reason": OPERATOR_RESIDENT, "resident": g.resident})
        if sum(1 for x in g.waiters if x.lane == "operator") >= getattr(g.a, "operator_depth", 5):
            ra = g.retry_after()
            return await reply(w, 429, {"error": "operator depth", "retryAfter": ra}, extra={"Retry-After": str(ra)})
    if lane == "agent":         # [#1] priority 0.5 bounded depth; permits dynamic llama/* context-profile switching
        if sum(1 for x in g.waiters if x.lane == "agent") >= getattr(g.a, "operator_depth", 5):
            ra = g.retry_after()
            return await reply(w, 429, {"error": "agent depth", "retryAfter": ra}, extra={"Retry-After": str(ra)})
    path = hd.get("x-upstream-path") or "/api/generate"
    if not path.startswith("/"):
        path = "/" + path
    now = time.monotonic()
    job = {"id": uuid.uuid4().hex[:12], "lane": lane, "serving": serving, "resident": resident,
           "body": body, "path": path, "state": "queued", "created": time.time(), "status": None, "result": None}
    if hd.get("x-correlation"):
        job["correlation"] = hd.get("x-correlation")
    g.jobs[job["id"]] = job
    save_job(g, job)
    publish_job(g, job)
    fut = asyncio.get_running_loop().create_future()
    wt = Waiter(lane, fut, now, next(g.seq), resident)
    wt.job = job
    wt.req = make_req_record(job["id"], "job", lane, resident, model_of(body), path, body, job.get("correlation"))
    job["_req"] = wt.req
    g.waiters.append(wt)
    pos = sum(1 for x in g.waiters if x is not wt) + (1 if g.busy else 0)
    asyncio.ensure_future(run_job(g, wt, job))
    g.pump()
    eta = g.switch_cost(resident) if g.resident and g.resident != resident else 0.0
    accepted = {"jobId": job["id"], "etaSeconds": round(eta + pos * g.look_s(), 3),
                "position": pos, "resident": resident}
    if resized:
        accepted["resized"] = resized
    return await reply(w, 202, accepted)


async def job_io(g, method, jid, w):
    job = g.jobs.get(jid)
    if not job or time.time() - job["created"] > job_ttl(g):
        return await reply(w, 404, {"error": "expired or unknown"})
    if method == "DELETE":
        if job["state"] != "queued":
            return await reply(w, 409, {"error": "already %s" % job["state"]})
        for wt in list(g.waiters):
            if getattr(wt, "job", None) is job:
                g.waiters.remove(wt)
                if not wt.fut.done():
                    wt.fut.cancel()
        job["state"] = "cancelled"
        if job.get("_req") is not None:
            job["_req"].update(state="cancelled", finishedAt=round(time.time(), 3))
            g.record_req(job["_req"])
        save_job(g, job)
        publish_job(g, job)
        return await reply(w, 200, {"cancelled": True})
    if job["state"] == "failed":
        return await reply(w, 502, {"jobId": jid, "state": "failed", "upstreamStatus": job.get("upstreamStatus"),
                                    "error": job.get("error") or "failed"})
    if job["state"] != "done":
        return await reply(w, 202, {"jobId": jid, "state": job["state"]})
    return await reply(w, 200, job_answer(job))


def upstream_of(g, resident):
    if str(resident).startswith("llama/"):
        return getattr(g.a, "llama_upstream_host", "127.0.0.1"), int(getattr(g.a, "llama_upstream_port", 11436))
    return g.a.upstream_host, g.a.upstream_port


async def refused_llama(g, resident, e):
    """[#4134] A llama resident that refuses the connection is a failed switch: back it off, stop it, reload prod."""
    if isinstance(e, ConnectionRefusedError) and str(resident).startswith("llama/") and g.resident == resident:
        await g.fail_llama(resident, resident, "%s refused the connection after a successful switch" % resident)


async def upstream(g, method, path, headers, body, w, extra, timeout, st, host=None, port=None, capture=None):
    """Forward one request; relay the response (head + raw body) with gate headers inserted. Every upstream step is bounded
    by `timeout` (asyncio.TimeoutError). st["status"] = the upstream status once the head is relayed to the client."""
    host = host or g.a.upstream_host
    port = g.a.upstream_port if port is None else port
    ur, uw = await asyncio.wait_for(asyncio.open_connection(host, port), timeout)
    try:
        h = "".join("%s: %s\r\n" % (k, v) for k, v in headers if k.lower() not in ("connection", "host", "proxy-connection"))
        uw.write(("%s %s HTTP/1.1\r\nHost: %s:%d\r\nConnection: close\r\n%s\r\n" % (
            method, path, host, port, h)).encode() + body)
        await asyncio.wait_for(uw.drain(), timeout)
        head = await asyncio.wait_for(ur.readuntil(b"\r\n\r\n"), timeout)
        lines = head[:-4].split(b"\r\n")
        keep = [l for l in lines[1:] if l.split(b":")[0].strip().lower() not in (b"connection",)]
        if capture is not None:
            for l in lines[1:]:
                if l.lower().startswith(b"transfer-encoding:") and b"chunked" in l.lower():
                    capture["chunked"] = True
        add = [("%s: %s" % kv).encode() for kv in extra.items()] + [b"Connection: close"]
        w.write(b"\r\n".join([lines[0]] + keep + add) + b"\r\n\r\n")
        st["status"] = int(lines[0].split()[1])
        while True:
            chunk = await asyncio.wait_for(ur.read(65536), timeout)
            if not chunk:
                break
            if capture is not None:
                rem = RESP_CAPTURE_CAP - len(capture["buf"])
                if rem > 0:
                    capture["buf"] += chunk[:rem]
                if len(chunk) > rem:
                    capture["truncated"] = True
            w.write(chunk)
            await w.drain()
    finally:
        uw.close()


async def unload_models(g):
    """Unload every resident model (keep_alive 0). Returns the names unloaded."""
    names = []
    try:
        r, wr = await asyncio.open_connection(g.a.upstream_host, g.a.upstream_port)
        wr.write(b"GET /api/ps HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n")
        raw = await r.read()
        wr.close()
        names = [m.get("name") for m in json.loads(raw.split(b"\r\n\r\n", 1)[1]).get("models", [])]
    except Exception:
        pass
    for n in names:
        body = json.dumps({"model": n, "keep_alive": 0}).encode()
        try:
            r, wr = await asyncio.open_connection(g.a.upstream_host, g.a.upstream_port)
            wr.write(b"POST /api/generate HTTP/1.1\r\nHost: x\r\nConnection: close\r\nContent-Type: application/json\r\n"
                     b"Content-Length: %d\r\n\r\n" % len(body) + body)
            await wr.drain()
            await r.read()
            wr.close()
        except Exception:
            pass
    return names


def same(a, b):
    """Constant-time compare on BYTES (a str compare_digest raises TypeError on non-ASCII input)."""
    return hmac.compare_digest(a.encode("utf-8", "surrogateescape"), b.encode("utf-8", "surrogateescape"))


async def handle_lease(g, method, rest, body, r, w):
    if method == "POST" and rest == "":
        try:
            req = json.loads(body) if body.strip() else {}
            want = float(req.get("ttlSeconds") or 0) if isinstance(req, dict) else -1
        except (ValueError, TypeError):
            want = -1
        if want < 0 or not math.isfinite(want):
            return await reply(w, 400, {"error": "body must be {} or {\"ttlSeconds\": n > 0}"})
        if g.lease_pending or g.lease_live():
            return await reply(w, 409, {"error": "lease held", "retryAfter": g.retry_after()})
        now = time.monotonic()
        g.pending_until = now + 2 * g.drain_s()             # TTL on the pending state: drain + unload deadlines
        disc = asyncio.ensure_future(r.read(1))           # EOF on the client socket = the CI job gave up
        try:
            while g.busy:                                 # drain the in-flight request, bounded
                if disc.done():
                    return
                if time.monotonic() - now > g.drain_s():
                    return await reply(w, 503, {"error": "drain deadline: the in-flight request outlived %.1f s" % g.drain_s(),
                                                "retryAfter": g.retry_after()}, extra={"Retry-After": g.retry_after()})
                await asyncio.sleep(0.02)
            try:
                unloaded = await asyncio.wait_for(unload_models(g), g.drain_s())
            except asyncio.TimeoutError:
                return await reply(w, 503, {"error": "model unload timed out", "retryAfter": 1}, extra={"Retry-After": 1})
            if disc.done():
                return                                    # never grant a lease to a client that has left
            ttl = g.lease_ttl(want)
            now = time.monotonic()
            g.lease = {"id": uuid.uuid4().hex[:12], "start": now, "expires": now + ttl, "ttl": ttl}
            g.arm_timer()
        finally:
            disc.cancel()
            g.pending_until = 0.0
            g.pump()
        return await reply(w, 200, {"leaseId": g.lease["id"], "ttlSeconds": round(ttl, 3), "capSeconds": g.a.lease_cap,
                                    "unloaded": unloaded})
    if method in ("PUT", "DELETE") and rest.startswith("/"):
        if not (g.lease_live() and same(g.lease["id"], rest[1:])):
            return await reply(w, 410, {"error": "no such lease (expired or released)"})
        if method == "DELETE":
            g.release()
            return await reply(w, 200, {"released": True})
        now = time.monotonic()
        g.lease["expires"] = min(g.lease["start"] + g.a.lease_cap, now + g.lease["ttl"])
        g.arm_timer()
        return await reply(w, 200, {"leaseId": g.lease["id"], "ttlSeconds": round(g.lease["expires"] - now, 3)})
    return await reply(w, 404, {"error": "not found"})


def deadline_of(hd):
    """X-Deadline-Ms: the client's own read timeout for this request (flap: its derived rung timeout)."""
    try:
        v = float(hd.get("x-deadline-ms", "")) / 1000.0
        return v if math.isfinite(v) and v > 0 else None
    except ValueError:
        return None


async def serve(g, r, w):
    try:
        try:
            head = await r.readuntil(b"\r\n\r\n")
        except Exception:
            return
        lines = head[:-4].decode("latin-1").split("\r\n")
        try:
            method, path, _ = lines[0].split(" ", 2)
            headers = [(k.strip(), v.strip()) for k, v in (l.split(":", 1) for l in lines[1:] if ":" in l)]
            hd = dict((k.lower(), v) for k, v in headers)
            n = int(hd.get("content-length", "0") or 0)
        except ValueError:
            return await reply(w, 400, {"error": "malformed request"})
        if "transfer-encoding" in hd:      # chunked bodies are refused explicitly, never dropped silently
            return await reply(w, 411, {"error": "send a Content-Length body (Transfer-Encoding is not supported)"})
        if n < 0 or n > MAX_BODY:
            return await reply(w, 413, {"error": "body too large"})
        body = await r.readexactly(n) if n else b""
        parts = path.split("/")
        if len(parts) < 3 or not same(parts[1], g.a.token):
            return await reply(w, 404, {"error": "not found"})
        seg = parts[2]
        if seg == "queue" and method == "GET":
            if len(parts) == 4 and parts[3] == "requests":
                return await reply(w, 200, g.requests_snapshot())
            g.note_next_at(hd)      # [#4142] the drain announces itself here before its first prod request
            if hd.get("x-prod-resident"):
                g.announce_prewarm(hd["x-prod-resident"].strip())
            return await reply(w, 200, g.snapshot())
        if seg == "metrics" and method == "GET":
            return await reply(w, 200, g.metrics(), "text/plain; version=0.0.4")
        if seg.startswith("lease"):
            return await handle_lease(g, method, path[len("/" + g.a.token + "/lease"):], body, r, w)
        if seg == "jobs" and len(parts) == 4 and method in ("GET", "DELETE"):
            return await job_io(g, method, parts[3], w)
        if seg == "events" and method == "GET":
            return await stream_events(g, r, w, hd)
        if seg == "events" and method == "POST":
            return await receive_event(g, body, w)
        if seg == "api" and len(parts) == 4:   # [#3744] legacy lane-less path (prod's deployed worker url) = prod / ollama
            seg, parts = "prod", parts[:2] + ["prod", "api/" + parts[3]]
        if seg not in LANES:
            return await reply(w, 404, {"error": "not found"})
        rest = parts[3:]
        serving = "ollama"
        if rest and rest[0] in SERVINGS:
            serving = rest[0]
            rest = rest[1:]
        api = "/".join(rest)
        if rest == ["jobs"] and method == "POST":
            return await submit_job(g, seg, serving, body, hd, w)
        if seg in ("operator", "agent"):       # [#4565/#1] jobs API only
            return await reply(w, 404, {"error": "%s lane takes jobs only" % seg})
        show = method == "POST" and api == "api/show"   # [#4104] metadata only: no slot, no resident change, no job
        if show or (method == "GET" and api in PROBE_PATHS):
            host = port = None
            if show and serving != "ollama":
                host, port = upstream_of(g, resident_key(serving, None))   # llama-server answers 404; passed through
            elif serving != "ollama":   # [#3760] a llama lane is probed on llama-server, never on Ollama
                want = resident_key(serving, None)
                if g.resident != want:
                    return await reply(w, 200, {"status": "idle", "resident": g.resident})
                host, port = upstream_of(g, want)
            st = {}
            try:
                await upstream(g, method, "/" + api, headers, body, w, {}, g.a.rung_timeout, st, host=host, port=port)
            except Exception:
                if "status" not in st:
                    await reply(w, 502, {"error": "upstream"})
            return
        if not (api.startswith("api/") or (serving != "ollama" and api.startswith("v1/"))):
            return await reply(w, 404, {"error": "not found"})
        if serving == "ollama" and method == "POST" and not model_of(body):
            return await reply(w, 400, {"error": "model missing"})
        lane, fwd = seg, "/" + api
        resident = resident_key(serving, model_of(body), num_ctx_of(body))
        resized = []
        if serving == "ollama":
            try:
                body, resized = pin_keepalive(body)
            except ImageGateError as e:
                return await reply(w, 400, e.body)
            headers = [(k, str(len(body)) if k.lower() == "content-length" else v) for k, v in headers]
            if resized:
                headers.append(("X-Gate-Image", ";".join(
                    "%dx%d->%dx%d" % (a["from"][0], a["from"][1], a["to"][0], a["to"][1]) for a in resized)))
        deadline = deadline_of(hd) if lane == "prod" else None
        if lane == "prod":
            g.note_next_at(hd)
            g.prod_seen = time.monotonic()
            g.prod_deadline = deadline or g.prod_deadline     # a deadline-less prod call keeps the last known one
        if lane == "prod" and g.resident and resident != g.resident and g.prod_bound(deadline, resident) <= 0:
            ra = max(1, math.ceil(g.switch_cost(resident)))
            return await reply(w, 503, {"queued": len(g.waiters), "retryAfter": ra, "reason": "switching"},
                               extra={"Retry-After": str(ra)})
        # prod never waits behind a lease
        if lane == "prod" and (g.lease_pending or g.lease_live()):
            ra = g.prod_retry(g.retry_after(), deadline, resident)
            return await reply(w, 503, {"queued": len(g.waiters), "retryAfter": ra, "reason": "lease"},
                               extra={"Retry-After": ra})
        now = time.monotonic()
        fut = asyncio.get_running_loop().create_future()
        wt = Waiter(lane, fut, now, next(g.seq), resident)
        wt.req = make_req_record(uuid.uuid4().hex[:12], "sync", lane, resident, model_of(body), fwd, body,
                                 hd.get("x-correlation"))
        ahead = g.order(now)
        g.waiters.append(wt)
        pos = sum(1 for x in ahead if (g.eff(x, now), x.arrival) <= (g.eff(wt, now), wt.arrival)) + (1 if g.busy else 0)
        g.pump()
        disc = asyncio.ensure_future(r.read(1))     # EOF on the client socket = client gave up
        bound = g.prod_bound(deadline, resident) if lane == "prod" else None
        await asyncio.wait({fut, disc}, timeout=bound, return_when=asyncio.FIRST_COMPLETED)
        if not wt.granted:
            if wt in g.waiters:
                g.waiters.remove(wt)
            if disc.done():
                wt.req.update(state="cancelled", finishedAt=round(time.time(), 3),
                              waitSeconds=round(time.monotonic() - now, 3), error="client disconnected while queued")
                g.record_req(wt.req)
                return                               # client left while queued
            disc.cancel()
            ra = g.prod_retry(g.retry_after(), deadline, resident) if lane == "prod" else g.retry_after()
            wt.req.update(state="rejected", status=503, finishedAt=round(time.time(), 3),
                          waitSeconds=round(time.monotonic() - now, 3), error="wait bound exceeded (queued)")
            g.record_req(wt.req)
            return await reply(w, 503, {"queued": len(g.waiters), "retryAfter": ra, "reason": "queued"},
                               extra={"Retry-After": ra})
        disc.cancel()
        if await g.switch_to(wt.resident) is False:
            err_msg = g.switch_error or "switch failed"
            wt.req.update(state="failed", status=502, error=err_msg, finishedAt=round(time.time(), 3),
                          durationSeconds=0.0)
            g.record_req(wt.req)
            if g.active_req is wt.req:
                g.active_req = None
            g.busy = None
            g.pump()
            return await reply(w, 502, {"error": err_msg})
        t0 = time.monotonic()
        st = {}
        capture = {"buf": bytearray(), "truncated": False, "chunked": False}
        err_msg = None
        host, uport = upstream_of(g, wt.resident)
        try:
            await upstream(g, method, fwd, headers, body, w,
                           {"X-Gate-Lane": lane, "X-Gate-Resident": wt.resident,
                            "X-Gate-Queue-Position": pos, "X-Gate-Wait-Seconds": round(t0 - now, 3)},
                           TIMEOUT_FACTOR * (deadline or g.a.rung_timeout), st, host, uport, capture=capture)
        except asyncio.TimeoutError:
            err_msg = "upstream did not answer within %.1f s" % (TIMEOUT_FACTOR * (deadline or g.a.rung_timeout))
            if "status" not in st:
                st["status"] = 504
                await reply(w, 504, {"error": err_msg})
            st["aborted"] = True
        except Exception as e:
            await refused_llama(g, wt.resident, e)
            err_msg = "upstream: %s" % type(e).__name__
            if "status" not in st:
                st["status"] = 502
                await reply(w, 502, {"error": err_msg})
            st["aborted"] = True
        finally:
            dt = time.monotonic() - t0
            code = st.get("status")
            ok_2xx = (not st.get("aborted")) and isinstance(code, int) and 200 <= code < 300
            if ok_2xx:     # only complete 2xx looks are service times; 5xx / aborts are not
                if lane != "prod":
                    g.quantum_left = max(0.0, g.quantum_left - dt)
                    g.quantum_spent += dt
                g.note_look(lane, wt.resident, dt)
                spawn_fits(g, wt.resident)
            resp, trunc = parse_captured_response(capture["buf"], chunked=capture["chunked"], truncated=capture["truncated"])
            wt.req.update(
                state="done" if ok_2xx else "failed",
                status=code,
                error=err_msg if err_msg else (None if ok_2xx else ("upstream answered %s" % code if code else "upstream failed")),
                finishedAt=round(time.time(), 3),
                durationSeconds=round(dt, 3),
                response=resp,
                responseTruncated=trunc,
            )
            g.record_req(wt.req)
            if g.active_req is wt.req:
                g.active_req = None
            g.busy = None
            g.pump()
    finally:
        try:
            w.close()
        except Exception:
            pass


async def amain(a):
    g = Gate(a)
    srv = await asyncio.start_server(lambda r, w: serve(g, r, w), a.listen_host, a.listen_port, limit=1 << 20)
    print("vlm-gate listening on %s:%d -> %s:%d" % (a.listen_host, a.listen_port, a.upstream_host, a.upstream_port), flush=True)
    async with srv:
        await srv.serve_forever()


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--listen-host", default="127.0.0.1")
    p.add_argument("--listen-port", type=int, default=11435)
    p.add_argument("--upstream-host", default="127.0.0.1")
    p.add_argument("--upstream-port", type=int, default=11434)
    p.add_argument("--rung-timeout", type=float, default=50.0,
                   help="FALLBACK rung timeout in seconds when a prod request carries no X-Deadline-Ms header "
                        "(flap's derived 9 frames x s/frame x 2); also sets the lease drain deadline (3 x this)")
    p.add_argument("--lease-bootstrap", type=float, default=1800.0, help="lease TTL before any lease has been released")
    p.add_argument("--lease-cap", type=float, default=10800.0,
                   help="hard cap on a lease's TTL and on its renewed lifetime (matches GPU_LEASE_MAX 3 h)")
    p.add_argument("--state-file", default=default_state_file(), help="longest released lease, kept across restarts")
    p.add_argument("--switch-cmd", default="", help="argv0 old-resident new-resident; empty keeps the measured no-op switch")
    p.add_argument("--llama-upstream-host", default="127.0.0.1")
    p.add_argument("--llama-upstream-port", type=int, default=11436, help="llama-server S1/S2 (#3744)")
    p.add_argument("--systemctl", default="", help="systemctl binary; empty skips unit start (set on mag02)")
    p.add_argument("--jobs-cap", type=int, default=500, help="queued plus running research jobs (#3744)")
    p.add_argument("--job-ttl", type=float, default=86400.0, help="seconds a job id remains fetchable (24h, #3744)")
    p.add_argument("--prod-live-seconds", type=float, default=1800.0,
                   help="prod counts as live this long after its last look; research admission is gated meanwhile (#3941). "
                        "Fallback when prod announces no next tick (X-Prod-Next-At); 2 x the 900 s drain period, so it never looks quiet between ticks (#3976)")
    p.add_argument("--prod-idle-seconds", type=float, default=120.0,
                   help="research (study / batch) is admitted only when no prod request was seen for this long, whatever X-Prod-Next-At "
                        "announces: a drain tick sends looks for minutes after its start (#4144). 0 = off")
    p.add_argument("--vram-free-mib", type=int, default=1024,
                   help="a switch ollama -> llama waits until Ollama lists no model and nvidia-smi reports used VRAM <= this (#4115)")
    p.add_argument("--nvidia-smi", default="nvidia-smi", help="nvidia-smi binary for the VRAM wait; empty or absent = /api/ps alone (#4115)")
    p.add_argument("--llama-ready-timeout", type=float, default=120.0,
                   help="seconds a switch to llama/* polls GET /health for 200 before it fails (#4134)")
    p.add_argument("--failed-switch-backoff", type=float, default=1800.0,
                   help="seconds a resident whose llama start failed gets no new switch; its jobs fail 502 meanwhile (#4115)")
    p.add_argument("--operator-depth", type=int, default=5,
                   help="operator-lane jobs allowed to wait; one more is refused 429 with retryAfter (#4565)")
    p.add_argument("--token",default=os.environ.get("VLM_GATE_TOKEN", ""))
    return p.parse_args(argv)


def main():
    a = parse()
    if len(a.token) < 8:
        sys.exit("vlm-gate: set VLM_GATE_TOKEN (>= 8 chars); refusing to run unauthenticated")
    try:
        asyncio.run(amain(a))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
