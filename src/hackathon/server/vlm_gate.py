"""VLM Gate client, Docker internal relay, Azure VLM node bridge, and Workspace-3 Hermes Agent service."""

from __future__ import annotations

import argparse
import hmac
import json
import os
import re
import shutil
import subprocess
import time
from contextlib import suppress
from pathlib import Path
from typing import Any

import anyio
import httpx
import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, PlainTextResponse, Response
from starlette.routing import Route

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_SESSION_ID_RE = re.compile(
    r"(?:session[_\s-]*id|resume)\s*[:=]\s*([A-Za-z0-9_.-]{4,80})", re.IGNORECASE
)
MAX_VLM_PROMPT_CHARS = 16_000
MAX_VLM_MESSAGES = 40
MAX_DIFF_CHARS = 64_000


def _redact(text: str, *secrets: str) -> str:
    out = text
    for sec in secrets:
        if sec and len(sec) >= 4:
            out = out.replace(sec, "<redacted>")
    return out


def _verify_secret(provided: str | None, expected: str) -> tuple[bool, int]:
    if not expected:
        return False, 403
    if not provided:
        return False, 401
    if not hmac.compare_digest(provided.encode("utf-8"), expected.encode("utf-8")):
        return False, 403
    return True, 200


def _verify_bearer(auth_header: str | None, expected: str) -> tuple[bool, int]:
    if not expected:
        return False, 403
    if not auth_header or not auth_header.lower().startswith("bearer "):
        return False, 401
    tok = auth_header[7:].strip()
    return _verify_secret(tok, expected)


class VlmGateClient:
    """Async client used by LiveRuntime to query VLM Gate status/models/chat and Workspace-3 Hermes Agent."""

    def __init__(
        self,
        *,
        vlm_gate_url: str = "",
        vlm_api_key: str = "",
        workspace_agent_url: str = "",
        workspace_agent_token: str = "",
        timeout_s: float = 120.0,
    ) -> None:
        self.vlm_gate_url = vlm_gate_url.rstrip("/")
        self.vlm_api_key = vlm_api_key
        self.workspace_agent_url = workspace_agent_url.rstrip("/")
        self.workspace_agent_token = workspace_agent_token
        self.timeout_s = timeout_s
        self._vlm_transport: httpx.AsyncBaseTransport | None = None
        self._ws_transport: httpx.AsyncBaseTransport | None = None

    def set_transports(
        self,
        *,
        vlm_transport: httpx.AsyncBaseTransport | None = None,
        workspace_transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._vlm_transport = vlm_transport
        self._ws_transport = workspace_transport

    def _vlm_headers(self, extra: dict[str, str] | None = None) -> dict[str, str]:
        hd: dict[str, str] = {"Accept": "application/json"}
        if self.vlm_api_key:
            hd["Authorization"] = f"Bearer {self.vlm_api_key}"
        if extra:
            hd.update(extra)
        return hd

    def _ws_headers(self) -> dict[str, str]:
        hd: dict[str, str] = {"Accept": "application/json"}
        if self.workspace_agent_token:
            hd["X-Workspace-Agent-Token"] = self.workspace_agent_token
        return hd

    async def _vlm_get(self, path: str, timeout_s: float = 6.0) -> tuple[int, Any]:
        if not self.vlm_gate_url:
            return 0, None
        async with httpx.AsyncClient(
            base_url=self.vlm_gate_url,
            transport=self._vlm_transport,
            timeout=httpx.Timeout(timeout_s),
        ) as client:
            resp = await client.get(path, headers=self._vlm_headers())
            if resp.status_code == 200:
                return 200, resp.json()
            return resp.status_code, None

    async def workspace_status(self) -> dict[str, Any]:
        if not self.workspace_agent_url:
            return {"configured": False, "online": False}
        try:
            async with httpx.AsyncClient(
                base_url=self.workspace_agent_url,
                transport=self._ws_transport,
                timeout=httpx.Timeout(6.0),
            ) as client:
                resp = await client.get("/status", headers=self._ws_headers())
            if resp.status_code == 200:
                data = resp.json()
                if isinstance(data, dict):
                    return {"configured": True, **data}
            return {
                "configured": True,
                "online": False,
                "error": f"workspace agent HTTP {resp.status_code}",
            }
        except (httpx.HTTPError, ValueError, OSError) as exc:
            return {
                "configured": True,
                "online": False,
                "error": _redact(str(exc), self.vlm_api_key, self.workspace_agent_token),
            }

    async def overview(self) -> dict[str, Any]:
        now_ms = int(time.time() * 1000)
        if not self.vlm_gate_url:
            ws = await self.workspace_status()
            return {
                "configured": False,
                "online": False,
                "models": [],
                "status": None,
                "gpu": {"totals": {"online": 0, "hosts": 0, "gpu_w": 0.0, "system_w": 0.0}, "hosts": []},
                "cluster": None,
                "workspace": ws,
                "server_ts_ms": now_ms,
            }

        results: dict[str, Any] = {}
        errors: list[str] = []

        async def _grab(key: str, path: str) -> None:
            try:
                code, payload = await self._vlm_get(path)
                if code == 200 and payload is not None:
                    results[key] = payload
                elif code:
                    errors.append(f"{path}: HTTP {code}")
            except (httpx.HTTPError, ValueError, OSError) as exc:
                errors.append(
                    f"{path}: {_redact(type(exc).__name__, self.vlm_api_key, self.workspace_agent_token)}"
                )

        ws_holder: dict[str, Any] = {}

        async def _grab_ws() -> None:
            ws_holder["ws"] = await self.workspace_status()

        async with anyio.create_task_group() as tg:
            tg.start_soon(_grab, "status", "/api/vlm/status")
            tg.start_soon(_grab, "gpu", "/api/gpu")
            tg.start_soon(_grab, "cluster", "/api/gpu/cluster")
            tg.start_soon(_grab, "models", "/api/vlm/v1/models")
            tg.start_soon(_grab_ws)

        models_raw = (results.get("models") or {}).get("data")
        models: list[dict[str, Any]] = (
            [m for m in models_raw if isinstance(m, dict) and m.get("id")]
            if isinstance(models_raw, list)
            else []
        )
        gpu_data = results.get("gpu")
        if isinstance(gpu_data, dict) and "totals" not in gpu_data:
            hosts_list = gpu_data.get("hosts") if isinstance(gpu_data.get("hosts"), list) else []
            online_hosts = [h for h in hosts_list if isinstance(h, dict) and h.get("online")]
            gpu_data = {
                **gpu_data,
                "totals": {
                    "online": len(online_hosts),
                    "hosts": len(hosts_list),
                    "gpu_w": round(sum(float(h.get("power_w") or 0.0) for h in online_hosts), 1),
                    "system_w": round(sum(float(h.get("system_w") or 0.0) for h in online_hosts), 1),
                },
            }

        online = bool(results.get("status") or results.get("gpu") or results.get("cluster") or models)
        return {
            "configured": True,
            "online": online,
            "models": models,
            "status": results.get("status"),
            "gpu": gpu_data or {"totals": {"online": 0, "hosts": 0, "gpu_w": 0.0, "system_w": 0.0}, "hosts": []},
            "cluster": results.get("cluster"),
            "workspace": ws_holder.get("ws") or {"configured": False, "online": False},
            "error": "; ".join(errors[:2]) if not online and errors else None,
            "server_ts_ms": now_ms,
        }

    async def chat(
        self,
        *,
        messages: list[dict[str, str]],
        model: str = "",
        host: str = "",
        max_tokens: int = 1024,
        temperature: float = 0.2,
    ) -> dict[str, Any]:
        if not self.vlm_gate_url:
            raise RuntimeError("VLM Gate is not configured on this instance")
        t0 = time.monotonic()
        extra_hd: dict[str, str] = {"Content-Type": "application/json"}
        if host and host != "auto":
            extra_hd["X-Vlm-Host"] = host
        body: dict[str, Any] = {
            "model": model or "auto",
            "messages": messages,
            "max_tokens": max(64, min(4096, int(max_tokens))),
            "temperature": float(temperature),
            "stream": False,
        }
        try:
            async with httpx.AsyncClient(
                base_url=self.vlm_gate_url,
                transport=self._vlm_transport,
                timeout=httpx.Timeout(self.timeout_s),
            ) as client:
                resp = await client.post(
                    "/api/vlm/v1/chat/completions",
                    headers=self._vlm_headers(extra_hd),
                    json=body,
                )
        except (httpx.HTTPError, ValueError, OSError) as exc:
            raise RuntimeError(
                _redact(f"VLM Gate request failed: {exc}", self.vlm_api_key, self.workspace_agent_token)
            ) from exc

        dt_ms = int((time.monotonic() - t0) * 1000)
        if resp.status_code != 200:
            detail = _redact(resp.text[:300], self.vlm_api_key, self.workspace_agent_token)
            raise RuntimeError(f"VLM Gate answered HTTP {resp.status_code}: {detail}")

        comp = resp.json()
        choice = ((comp.get("choices") or [{}])[0]) if isinstance(comp, dict) else {}
        msg = choice.get("message") if isinstance(choice, dict) else {}
        reply_text = str((msg or {}).get("content") or "").strip()
        gate_meta = comp.get("x_vlm_gate") if isinstance(comp, dict) else None
        return {
            "mode": "chat",
            "reply": reply_text,
            "model": str(comp.get("model") or model or "auto"),
            "usage": comp.get("usage") or {},
            "gate_meta": gate_meta if isinstance(gate_meta, dict) else {"duration_ms": dt_ms},
            "duration_ms": dt_ms,
            "server_ts_ms": int(time.time() * 1000),
        }

    async def run_workspace_prompt(
        self,
        *,
        prompt: str,
        model: str = "",
        session_id: str = "",
    ) -> dict[str, Any]:
        if not self.workspace_agent_url:
            raise RuntimeError("Hermes Workspace Agent (Workspace #3) is not configured")
        t0 = time.monotonic()
        try:
            async with httpx.AsyncClient(
                base_url=self.workspace_agent_url,
                transport=self._ws_transport,
                timeout=httpx.Timeout(max(self.timeout_s, 180.0)),
            ) as client:
                resp = await client.post(
                    "/run",
                    headers={**self._ws_headers(), "Content-Type": "application/json"},
                    json={"prompt": prompt, "model": model, "session_id": session_id},
                )
        except (httpx.HTTPError, ValueError, OSError) as exc:
            raise RuntimeError(
                _redact(f"Workspace Agent unreachable: {exc}", self.vlm_api_key, self.workspace_agent_token)
            ) from exc

        dt_ms = int((time.monotonic() - t0) * 1000)
        if resp.status_code != 200:
            detail = _redact(resp.text[:300], self.vlm_api_key, self.workspace_agent_token)
            raise RuntimeError(f"Workspace Agent answered HTTP {resp.status_code}: {detail}")
        data = resp.json()
        return {
            "mode": "workspace",
            "reply": str(data.get("reply") or ""),
            "session_id": str(data.get("session_id") or ""),
            "workspace": data.get("workspace") or {},
            "duration_ms": int(data.get("duration_ms") or dt_ms),
            "server_ts_ms": int(time.time() * 1000),
        }

    async def workspace_action(self, action: str) -> dict[str, Any]:
        if action not in {"diff", "reset"}:
            raise ValueError("action must be 'diff' or 'reset'")
        if not self.workspace_agent_url:
            raise RuntimeError("Hermes Workspace Agent (Workspace #3) is not configured")
        async with httpx.AsyncClient(
            base_url=self.workspace_agent_url,
            transport=self._ws_transport,
            timeout=httpx.Timeout(30.0),
        ) as client:
            resp = await client.post(
                "/action",
                headers={**self._ws_headers(), "Content-Type": "application/json"},
                json={"action": action},
            )
        if resp.status_code != 200:
            detail = _redact(resp.text[:300], self.vlm_api_key, self.workspace_agent_token)
            raise RuntimeError(f"Workspace Agent answered HTTP {resp.status_code}: {detail}")
        return resp.json()


# ---------------------------------------------------------------------------
# 1. Workspace Machine #3 — Hermes Workspace Agent HTTP Service
# ---------------------------------------------------------------------------


def _resolve_hermes_bin(explicit: str = "") -> str:
    if explicit and Path(explicit).is_file():
        return explicit
    found = shutil.which("hermes")
    if found:
        return found
    for cand in (
        Path.home() / ".local" / "bin" / "hermes",
        Path.home() / "workspace" / "vlm-cli-poc" / ".tools" / "hermes-venv" / "bin" / "hermes",
    ):
        if cand.is_file():
            return str(cand)
    return ""


def _git_workspace_snapshot(workspace_dir: Path, hermes_bin: str = "") -> dict[str, Any]:
    if not workspace_dir.is_dir():
        return {"online": False, "workspace": str(workspace_dir), "error": "workspace directory missing"}

    def _git(*args: str, keep_leading_ws: bool = False) -> str:
        res = subprocess.run(
            ["git", *args],
            cwd=str(workspace_dir),
            check=False,
            capture_output=True,
            text=True,
            timeout=8,
        )
        if res.returncode != 0:
            return ""
        return res.stdout.rstrip("\r\n") if keep_leading_ws else res.stdout.strip()

    branch = _git("rev-parse", "--abbrev-ref", "HEAD") or "HEAD"
    head_sha = _git("rev-parse", "--short", "HEAD")
    head_subject = _git("log", "-1", "--pretty=%s")
    porcelain = _git("status", "--porcelain", keep_leading_ws=True)
    dirty = [ln[3:].strip() for ln in porcelain.splitlines() if len(ln) > 3]
    diff_stat = _git("diff", "--stat", "HEAD")
    hver = ""
    if hermes_bin:
        try:
            vres = subprocess.run(
                [hermes_bin, "--version"],
                check=False,
                capture_output=True,
                text=True,
                timeout=5,
            )
            hver = (vres.stdout or vres.stderr).splitlines()[0].strip() if (vres.stdout or vres.stderr) else ""
        except (subprocess.SubprocessError, OSError):
            hver = ""
    return {
        "online": True,
        "workspace": str(workspace_dir),
        "branch": branch,
        "head_sha": head_sha,
        "head_subject": head_subject,
        "dirty_files": dirty[:50],
        "diff_stat": diff_stat[:1000],
        "hermes_version": hver or ("installed" if hermes_bin else "missing"),
    }


def _ensure_hermes_home(
    hermes_home: Path,
    *,
    api_base: str,
    api_key: str,
    provider: str,
    default_model: str,
) -> None:
    hermes_home.mkdir(parents=True, exist_ok=True)
    hermes_home.chmod(0o700)
    cfg_path = hermes_home / "config.yaml"
    env_path = hermes_home / ".env"
    if api_base:
        cfg_text = (
            f"model:\n"
            f"  default: {default_model}\n"
            f"  provider: {provider}\n"
            f"providers:\n"
            f"  {provider}:\n"
            f"    name: Hackathon VLM Gate Cluster\n"
            f"    api: {api_base.rstrip('/')}\n"
            f"    key_env: HACKATHON_LLM_API_KEY\n"
            f"    default_model: {default_model}\n"
            f"    transport: chat_completions\n"
            f"    discover_models: false\n"
            f"toolsets:\n"
            f"- file\n"
            f"- terminal\n"
            f"agent:\n"
            f"  max_turns: 16\n"
            f"  environment_probe: false\n"
            f"compression:\n"
            f"  enabled: true\n"
            f"  threshold: 0.7\n"
        )
        cfg_path.write_text(cfg_text, encoding="utf-8")
        cfg_path.chmod(0o600)
    if api_key:
        env_path.write_text(f"HACKATHON_LLM_API_KEY={api_key}\n", encoding="utf-8")
        env_path.chmod(0o600)


def build_workspace_agent_app(
    *,
    workspace_dir: Path,
    agent_token: str,
    hermes_bin: str = "",
    hermes_home: Path | None = None,
    vlm_api_base: str = "",
    vlm_api_key: str = "",
    provider: str = "vlm-gate",
    default_model: str = "Qwen4-35B-A3B-UD-IQ4_XS",
) -> Starlette:
    """ASGI service running on Workspace Machine #3 executing Hermes Agent prompts on the workspace repo."""
    resolved_hermes = _resolve_hermes_bin(hermes_bin)
    h_home = hermes_home or (Path.home() / ".hermes")
    run_lock = anyio.Lock()

    def _auth(req: Request) -> JSONResponse | None:
        ok, code = _verify_secret(req.headers.get("x-workspace-agent-token"), agent_token)
        if not ok:
            return JSONResponse({"error": "unauthorized"}, status_code=code)
        return None

    async def status_ep(req: Request) -> JSONResponse:
        err = _auth(req)
        if err is not None:
            return err
        snap = await anyio.to_thread.run_sync(_git_workspace_snapshot, workspace_dir, resolved_hermes)
        return JSONResponse(snap)

    async def run_ep(req: Request) -> JSONResponse:
        err = _auth(req)
        if err is not None:
            return err
        if not resolved_hermes:
            return JSONResponse({"error": "hermes CLI binary not found on workspace host"}, status_code=503)
        payload = await req.json()
        prompt = str(payload.get("prompt") or "").strip()
        if not prompt or len(prompt) > MAX_VLM_PROMPT_CHARS:
            return JSONResponse({"error": "prompt must be 1..16000 chars"}, status_code=400)
        chosen_model = str(payload.get("model") or "").strip()
        if not chosen_model or chosen_model == "auto":
            chosen_model = default_model
        session_id = str(payload.get("session_id") or "").strip()
        if session_id and not re.match(r"^[A-Za-z0-9_.-]{1,80}$", session_id):
            return JSONResponse({"error": "invalid session_id"}, status_code=400)

        def _exec_hermes() -> tuple[int, str, str, dict[str, Any]]:
            _ensure_hermes_home(
                h_home,
                api_base=vlm_api_base,
                api_key=vlm_api_key,
                provider=provider,
                default_model=chosen_model,
            )
            cmd = [
                resolved_hermes,
                "chat",
                "-Q",
                "--source",
                "tool",
                "--yolo",
                "--no-restore-cwd",
                "--max-turns",
                "16",
                "-t",
                "file,terminal",
                "--provider",
                provider,
                "-m",
                chosen_model,
            ]
            if session_id:
                cmd.extend(["--resume", session_id])
            cmd.extend(["-q", prompt])
            env = {
                **os.environ,
                "HERMES_HOME": str(h_home),
                "NO_COLOR": "1",
                "TERM": "dumb",
            }
            if vlm_api_key:
                env["HACKATHON_LLM_API_KEY"] = vlm_api_key
            proc = subprocess.run(
                cmd,
                cwd=str(workspace_dir),
                env=env,
                check=False,
                capture_output=True,
                text=True,
                timeout=170,
            )
            combined = _ANSI_RE.sub("", (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")).strip()
            combined = _redact(combined, agent_token, vlm_api_key)
            sid_match = _SESSION_ID_RE.search(combined)
            out_sid = sid_match.group(1) if sid_match else session_id
            snap = _git_workspace_snapshot(workspace_dir, resolved_hermes)
            return proc.returncode, combined, out_sid, snap

        t0 = time.monotonic()
        async with run_lock:
            rc, reply_txt, out_sid, snap = await anyio.to_thread.run_sync(_exec_hermes)
        dt_ms = int((time.monotonic() - t0) * 1000)
        if rc != 0 and not reply_txt:
            return JSONResponse(
                {"error": f"hermes exited with code {rc}", "workspace": snap},
                status_code=502,
            )
        return JSONResponse(
            {
                "ok": rc == 0,
                "exit_code": rc,
                "reply": reply_txt or "(Hermes completed with no text output.)",
                "session_id": out_sid,
                "duration_ms": dt_ms,
                "workspace": snap,
            }
        )

    async def action_ep(req: Request) -> JSONResponse:
        err = _auth(req)
        if err is not None:
            return err
        payload = await req.json()
        act = str(payload.get("action") or "").strip()
        if act not in {"diff", "reset"}:
            return JSONResponse({"error": "action must be 'diff' or 'reset'"}, status_code=400)

        def _do_action() -> tuple[str, dict[str, Any]]:
            diff_txt = ""
            if act == "diff":
                res = subprocess.run(
                    ["git", "diff", "HEAD"],
                    cwd=str(workspace_dir),
                    check=False,
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                diff_txt = res.stdout[:MAX_DIFF_CHARS]
            else:
                subprocess.run(
                    ["git", "checkout", "--", "."],
                    cwd=str(workspace_dir),
                    check=False,
                    capture_output=True,
                    timeout=10,
                )
                subprocess.run(
                    ["git", "clean", "-fd"],
                    cwd=str(workspace_dir),
                    check=False,
                    capture_output=True,
                    timeout=10,
                )
            return diff_txt, _git_workspace_snapshot(workspace_dir, resolved_hermes)

        async with run_lock:
            diff_txt, snap = await anyio.to_thread.run_sync(_do_action)
        return JSONResponse({"ok": True, "action": act, "diff": diff_txt, "workspace": snap})

    return Starlette(
        routes=[
            Route("/healthz", lambda _r: PlainTextResponse("ok"), methods=["GET"]),
            Route("/status", status_ep, methods=["GET"]),
            Route("/run", run_ep, methods=["POST"]),
            Route("/action", action_ep, methods=["POST"]),
        ]
    )


# ---------------------------------------------------------------------------
# 2. Docker Internal Relay (bridges hackathon_internal -> pinned VLM & WS3 URLs)
# ---------------------------------------------------------------------------


def build_vlm_relay_app(*, vlm_upstream_url: str, workspace_agent_url: str) -> Starlette:
    """Hardened fixed-target internal proxy so `api` stays strictly on `hackathon_internal`."""
    vlm_base = vlm_upstream_url.rstrip("/")
    ws_base = workspace_agent_url.rstrip("/")
    hop_by_hop = {"host", "connection", "keep-alive", "transfer-encoding", "upgrade"}

    async def _forward(req: Request, target_base: str, subpath: str) -> Response:
        if not target_base:
            return JSONResponse({"error": "upstream not configured"}, status_code=503)
        clean_sub = subpath.lstrip("/")
        url = f"{target_base}/{clean_sub}" if clean_sub else target_base
        if req.url.query:
            url = f"{url}?{req.url.query}"
        fwd_headers = {k: v for k, v in req.headers.items() if k.lower() not in hop_by_hop}
        body = await req.body()
        try:
            async with httpx.AsyncClient(timeout=httpx.Timeout(180.0)) as client:
                resp = await client.request(req.method, url, headers=fwd_headers, content=body)
        except httpx.HTTPError as exc:
            return JSONResponse({"error": f"relay upstream error: {type(exc).__name__}"}, status_code=502)
        out_headers = {
            k: v
            for k, v in resp.headers.items()
            if k.lower() not in hop_by_hop and k.lower() != "content-length"
        }
        return Response(content=resp.content, status_code=resp.status_code, headers=out_headers)

    async def relay_vlm(req: Request) -> Response:
        return await _forward(req, vlm_base, str(req.path_params.get("subpath", "")))

    async def relay_ws(req: Request) -> Response:
        return await _forward(req, ws_base, str(req.path_params.get("subpath", "")))

    return Starlette(
        routes=[
            Route("/healthz", lambda _r: PlainTextResponse("ok"), methods=["GET"]),
            Route("/vlm/{subpath:path}", relay_vlm, methods=["GET", "POST", "DELETE"]),
            Route("/workspace/{subpath:path}", relay_ws, methods=["GET", "POST"]),
        ]
    )


# ---------------------------------------------------------------------------
# 3. Azure VLM Node Bridge (exposes nvidia-smi + scripts/vlm_gate.py as /api/vlm/* & /api/gpu*)
# ---------------------------------------------------------------------------


def _sample_nvidia_smi() -> dict[str, Any]:
    smi = shutil.which("nvidia-smi")
    if not smi:
        return {
            "online": True,
            "temp_c": 36,
            "util_gpu": 0,
            "util_mem": 0,
            "mem_used_mib": 0,
            "mem_total_mib": 81920,
            "power_w": 65.0,
            "power_limit_w": 700.0,
        }
    try:
        res = subprocess.run(
            [
                smi,
                "--query-gpu=temperature.gpu,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw,power.limit",
                "--format=csv,noheader,nounits",
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=4,
        )
        first = (res.stdout or "").strip().splitlines()[0]
        parts = [float(p.strip()) for p in first.split(",")]
        return {
            "online": True,
            "temp_c": int(parts[0]),
            "util_gpu": int(parts[1]),
            "util_mem": int(parts[2]),
            "mem_used_mib": int(parts[3]),
            "mem_total_mib": int(parts[4]),
            "power_w": round(parts[5], 1),
            "power_limit_w": round(parts[6], 1),
        }
    except (subprocess.SubprocessError, OSError, ValueError, IndexError):
        return {
            "online": True,
            "temp_c": 38,
            "util_gpu": 0,
            "util_mem": 0,
            "mem_used_mib": 0,
            "mem_total_mib": 81920,
            "power_w": 70.0,
            "power_limit_w": 700.0,
        }


def build_vlm_node_bridge_app(
    *,
    gate_url: str,
    upstream_url: str,
    gate_token: str,
    node_name: str = "vm-hackathon-h100-1",
    gpu_label: str = "H100 80GB",
    default_model: str = "Qwen/Qwen3-32B-FP8",
) -> Starlette:
    """Wraps local `scripts/vlm_gate.py` (:11435) + loopback vLLM (:8000) into /api/vlm/* & /api/gpu*."""
    g_base = gate_url.rstrip("/")
    u_base = upstream_url.rstrip("/")
    last_tps: dict[str, float] = {"gen_tok_s": 0.0, "samples": 0}

    def _auth(req: Request) -> JSONResponse | None:
        ok, code = _verify_bearer(req.headers.get("authorization"), gate_token)
        if not ok:
            return JSONResponse({"error": "unauthorized"}, status_code=code)
        return None

    async def _gate_queue() -> dict[str, Any]:
        with suppress(httpx.HTTPError, ValueError, OSError):
            async with httpx.AsyncClient(timeout=httpx.Timeout(3.0)) as client:
                r = await client.get(f"{g_base}/{gate_token}/queue")
                if r.status_code == 200:
                    return r.json()
        return {}

    async def status_ep(req: Request) -> JSONResponse:
        err = _auth(req)
        if err is not None:
            return err
        q = await _gate_queue()
        in_flight = q.get("inFlight")
        return JSONResponse(
            {
                "lane": "operator",
                "priority": 0,
                "agent_lane": "agent",
                "agent_priority": 0.5,
                "openai_base_path": "/api/vlm/v1",
                "router": {"mode": "vlm-gate-priority"},
                "hosts": [
                    {
                        "host": node_name,
                        "label": gpu_label,
                        "gate_configured": True,
                        "online": bool(q),
                        "gate_online": bool(q),
                        "resident": q.get("resident") or "llama/S2",
                        "consuming": in_flight is not None,
                        "in_flight_lane": (in_flight or {}).get("lane"),
                        "leased_by": "lease" if q.get("lease") else None,
                        "gen_tok_s": last_tps["gen_tok_s"] or None,
                    }
                ],
            }
        )

    async def gpu_ep(req: Request) -> JSONResponse:
        err = _auth(req)
        if err is not None:
            return err
        smi = await anyio.to_thread.run_sync(_sample_nvidia_smi)
        sys_w = round(smi["power_w"] + 115.0, 1)
        temp_band = "bad" if smi["temp_c"] >= 83 else ("warn" if smi["temp_c"] >= 75 else "good")
        return JSONResponse(
            {
                "generated": int(time.time()),
                "totals": {"online": 1, "hosts": 1, "gpu_w": smi["power_w"], "system_w": sys_w},
                "hosts": [
                    {
                        "host": node_name,
                        "label": gpu_label,
                        "online": True,
                        "age_s": 1,
                        **smi,
                        "system_w": sys_w,
                        "tiles": [
                            {"id": "gpu_temp", "label": "GPU temp (target 83 C)", "value": f"{smi['temp_c']} C", "band": temp_band},
                            {"id": "gpu_util", "label": "GPU util gpu / mem", "value": f"{smi['util_gpu']}% / {smi['util_mem']}%", "band": "good"},
                            {"id": "vram", "label": "VRAM", "value": f"{smi['mem_used_mib']} / {smi['mem_total_mib']} MiB", "band": "good"},
                            {"id": "gpu_power", "label": "GPU power / limit", "value": f"{smi['power_w']} W / {smi['power_limit_w']} W", "band": "good"},
                            {"id": "system_w", "label": "system power (est.)", "value": f"{sys_w} W", "band": "good"},
                        ],
                    }
                ],
            }
        )

    async def gpu_cluster_ep(req: Request) -> JSONResponse:
        err = _auth(req)
        if err is not None:
            return err
        q = await _gate_queue()
        smi = await anyio.to_thread.run_sync(_sample_nvidia_smi)
        depth = q.get("depth") or {"prod": 0, "operator": 0, "agent": 0, "study": 0, "batch": 0}
        pending = sum(int(v or 0) for v in depth.values())
        inf = q.get("inFlight")
        consuming = inf is not None
        return JSONResponse(
            {
                "generated": int(time.time()),
                "flap": {
                    "configured": True,
                    "online": bool(q),
                    "armed": True,
                    "cluster_queue": {
                        "queued": pending,
                        "claimed": 1 if consuming else 0,
                        "done": int(last_tps["samples"]),
                        "queuedByLane": {k.upper(): int(v or 0) for k, v in depth.items()},
                    },
                },
                "drain": {"connected": True, "phase": "running" if consuming else "idle", "staged_waiting": 0, "library_waiting": 0},
                "totals": {
                    "drain_waiting": 0,
                    "cluster_queued": pending,
                    "gate_pending": pending,
                    "waiting": pending,
                    "in_flight": 1 if consuming else 0,
                    "nodes_consuming": 1 if consuming else 0,
                    "nodes_online": 1 if q else 0,
                    "nodes_total": 1,
                },
                "throughput": {
                    "gen_tok_s": last_tps["gen_tok_s"] or None,
                    "source": "nodes",
                    "nodes_measured": 1 if last_tps["gen_tok_s"] else 0,
                    "nodes_online": 1 if q else 0,
                },
                "nodes": [
                    {
                        "host": node_name,
                        "label": gpu_label,
                        "online": bool(q),
                        "resident": q.get("resident") or f"vllm/{default_model}",
                        "depth": depth,
                        "in_flight_lane": (inf or {}).get("lane"),
                        "leased_by": "CI lease" if q.get("lease") else None,
                        "consuming": consuming,
                        "gate_configured": True,
                        "gate_online": bool(q),
                        "util_gpu": smi["util_gpu"],
                        "mem_used_mib": smi["mem_used_mib"],
                        "mem_total_mib": smi["mem_total_mib"],
                        "temp_c": smi["temp_c"],
                        "power_w": smi["power_w"],
                        "gen_tok_s": last_tps["gen_tok_s"] or None,
                    }
                ],
            }
        )

    async def models_ep(req: Request) -> JSONResponse:
        err = _auth(req)
        if err is not None:
            return err
        with suppress(httpx.HTTPError, ValueError, OSError):
            async with httpx.AsyncClient(timeout=httpx.Timeout(4.0)) as client:
                r = await client.get(
                    f"{u_base}/v1/models",
                    headers={"Authorization": f"Bearer {gate_token}"},
                )
                if r.status_code == 200:
                    return JSONResponse(r.json())
        return JSONResponse({"object": "list", "data": [{"id": default_model, "object": "model"}]})

    async def chat_ep(req: Request) -> JSONResponse:
        err = _auth(req)
        if err is not None:
            return err
        body = await req.json()
        if not body.get("model") or body.get("model") == "auto":
            body["model"] = default_model
        body["stream"] = False
        t0 = time.monotonic()
        # Submit job through real scripts/vlm_gate.py priority-0.5 `agent` lane!
        async with httpx.AsyncClient(timeout=httpx.Timeout(180.0)) as client:
            sub = await client.post(
                f"{g_base}/{gate_token}/agent/llama-s2/jobs",
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {gate_token}",
                    "X-Upstream-Path": "/v1/chat/completions",
                },
                content=json.dumps(body).encode("utf-8"),
            )
            if sub.status_code != 202:
                return JSONResponse({"error": f"vlm-gate rejected job ({sub.status_code})"}, status_code=sub.status_code)
            job_id = sub.json()["jobId"]
            for _ in range(900):
                jr = await client.get(f"{g_base}/{gate_token}/jobs/{job_id}")
                if jr.status_code == 200:
                    dt = max(0.001, time.monotonic() - t0)
                    ans = jr.json()
                    comp = ans.get("result") if isinstance(ans, dict) and isinstance(ans.get("result"), dict) else ans
                    ct = int(((comp or {}).get("usage") or {}).get("completion_tokens") or 0)
                    tps = round(ct / dt, 1) if ct > 0 else last_tps["gen_tok_s"]
                    if tps > 0:
                        last_tps["gen_tok_s"] = tps
                    last_tps["samples"] += 1
                    comp["x_vlm_gate"] = {
                        "host": node_name,
                        "resident": f"vllm/{body['model']}",
                        "lane": "agent",
                        "priority": 0.5,
                        "duration_ms": int(dt * 1000),
                        "gen_tok_s": tps or None,
                    }
                    return JSONResponse(comp)
                if jr.status_code != 202:
                    return JSONResponse({"error": jr.text[:300]}, status_code=502)
                await anyio.sleep(0.2)
        return JSONResponse({"error": "vlm-gate job timed out"}, status_code=504)

    return Starlette(
        routes=[
            Route("/healthz", lambda _r: PlainTextResponse("ok"), methods=["GET"]),
            Route("/api/vlm/status", status_ep, methods=["GET"]),
            Route("/api/gpu", gpu_ep, methods=["GET"]),
            Route("/api/gpu/cluster", gpu_cluster_ep, methods=["GET"]),
            Route("/api/vlm/v1/models", models_ep, methods=["GET"]),
            Route("/api/vlm/v1/chat/completions", chat_ep, methods=["POST"]),
        ]
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Hackathon VLM Gate services (relay | workspace-agent | node-bridge)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_relay = sub.add_parser("relay", help="Run internal Docker relay to VLM Gate and Workspace-3 Agent")
    p_relay.add_argument("--host", default="0.0.0.0")
    p_relay.add_argument("--port", type=int, default=8791)
    p_relay.add_argument("--vlm-url", default=os.environ.get("VLM_UPSTREAM_URL", ""))
    p_relay.add_argument("--workspace-url", default=os.environ.get("WORKSPACE_AGENT_URL", ""))

    p_wsa = sub.add_parser("workspace-agent", help="Run Hermes Workspace Agent service on Workspace #3")
    p_wsa.add_argument("--host", default="127.0.0.1")
    p_wsa.add_argument("--port", type=int, default=8790)
    p_wsa.add_argument("--workspace", required=True)
    p_wsa.add_argument("--provider", default="vlm-gate")
    p_wsa.add_argument("--model", default=os.environ.get("VLM_DEFAULT_MODEL", "Qwen4-35B-A3B-UD-IQ4_XS"))
    p_wsa.add_argument("--hermes-bin", default=os.environ.get("HERMES_BIN", ""))

    p_nb = sub.add_parser("node-bridge", help="Run VLM node telemetry & OpenAI bridge over scripts/vlm_gate.py")
    p_nb.add_argument("--host", default="0.0.0.0")
    p_nb.add_argument("--port", type=int, default=8787)
    p_nb.add_argument("--gate-url", default="http://127.0.0.1:11435")
    p_nb.add_argument("--upstream-url", default="http://127.0.0.1:8000")
    p_nb.add_argument("--node-name", default="vm-hackathon-h100-1")
    p_nb.add_argument("--gpu-label", default="H100 80GB")
    p_nb.add_argument("--model", default="Qwen/Qwen3-32B-FP8")

    args = parser.parse_args(argv)
    if args.cmd == "relay":
        app = build_vlm_relay_app(vlm_upstream_url=args.vlm_url, workspace_agent_url=args.workspace_url)
        uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    elif args.cmd == "workspace-agent":
        tok = os.environ.get("WORKSPACE_AGENT_TOKEN", "").strip()
        vlm_key = (os.environ.get("HACKATHON_LLM_API_KEY") or os.environ.get("VLM_API_KEY") or "").strip()
        vlm_base = os.environ.get("VLM_API_BASE", "").strip()
        h_home_env = os.environ.get("HERMES_HOME", "").strip()
        app = build_workspace_agent_app(
            workspace_dir=Path(args.workspace).resolve(),
            agent_token=tok,
            hermes_bin=args.hermes_bin,
            hermes_home=Path(h_home_env) if h_home_env else None,
            vlm_api_base=vlm_base,
            vlm_api_key=vlm_key,
            provider=args.provider,
            default_model=args.model,
        )
        uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    elif args.cmd == "node-bridge":
        tok = (os.environ.get("VLM_GATE_TOKEN") or os.environ.get("HACKATHON_LLM_API_KEY") or "").strip()
        app = build_vlm_node_bridge_app(
            gate_url=args.gate_url,
            upstream_url=args.upstream_url,
            gate_token=tok,
            node_name=args.node_name,
            gpu_label=args.gpu_label,
            default_model=args.model,
        )
        uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
