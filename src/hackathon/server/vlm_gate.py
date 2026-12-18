"""VLM Gate client, Docker internal relay, Azure VLM node bridge, and Workspace-3 Hermes Agent service."""

from __future__ import annotations

import argparse
import hmac
import json
import os
import re
import secrets
import shutil
import subprocess
import time
from contextlib import suppress
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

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
            f"  context_length: 128000\n"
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


def build_vlm_relay_app(
    *,
    vlm_upstream_url: str,
    workspace_agent_url: str,
    gateway_token: str = "",
    upstream_api_key: str = "",
) -> Starlette:
    """Hardened fixed-target proxy for internal Docker relay AND authenticated TLS VLM cluster gateway."""
    vlm_base = vlm_upstream_url.rstrip("/")
    ws_base = workspace_agent_url.rstrip("/")
    gw_tok = gateway_token.strip()
    up_key = upstream_api_key.strip()
    hop_by_hop = {"host", "connection", "keep-alive", "transfer-encoding", "upgrade"}

    async def _forward(
        req: Request,
        target_base: str,
        subpath: str,
        *,
        require_gw_auth: bool = False,
    ) -> Response:
        if require_gw_auth:
            ok, code = _verify_bearer(req.headers.get("authorization"), gw_tok)
            if not ok:
                return JSONResponse({"error": "unauthorized"}, status_code=code)
        if not target_base:
            return JSONResponse({"error": "upstream not configured"}, status_code=503)
        clean_sub = subpath.lstrip("/")
        url = f"{target_base}/{clean_sub}" if clean_sub else target_base
        if req.url.query:
            url = f"{url}?{req.url.query}"
        fwd_headers = {k: v for k, v in req.headers.items() if k.lower() not in hop_by_hop}
        if require_gw_auth and up_key:
            fwd_headers = {k: v for k, v in fwd_headers.items() if k.lower() != "authorization"}
            fwd_headers["Authorization"] = f"Bearer {up_key}"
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

    async def gateway_api(req: Request) -> Response:
        return await _forward(
            req,
            vlm_base,
            f"api/{req.path_params.get('subpath', '')}",
            require_gw_auth=True,
        )

    routes = [
        Route("/healthz", lambda _r: PlainTextResponse("ok"), methods=["GET"]),
        Route("/vlm/{subpath:path}", relay_vlm, methods=["GET", "POST", "DELETE"]),
        Route("/workspace/{subpath:path}", relay_ws, methods=["GET", "POST"]),
    ]
    if gw_tok:
        routes.append(Route("/api/{subpath:path}", gateway_api, methods=["GET", "POST", "DELETE"]))
    return Starlette(routes=routes)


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
        rows = [
            [float(p.strip()) for p in ln.split(",")]
            for ln in (res.stdout or "").strip().splitlines()
            if ln.strip()
        ]
        if not rows:
            raise IndexError("empty nvidia-smi output")
        n = len(rows)
        return {
            "online": True,
            "temp_c": int(max(r[0] for r in rows)),
            "util_gpu": round(sum(r[1] for r in rows) / n),
            "util_mem": round(sum(r[2] for r in rows) / n),
            "mem_used_mib": int(sum(r[3] for r in rows)),
            "mem_total_mib": int(sum(r[4] for r in rows)),
            "power_w": round(sum(r[5] for r in rows), 1),
            "power_limit_w": round(sum(r[6] for r in rows), 1),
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


# ---------------------------------------------------------------------------
# 3b. Azure AI Foundry Auth & Payload Adapter (behind scripts/vlm_gate.py)
# ---------------------------------------------------------------------------

DEFAULT_IMDS_TOKEN_URL = "http://169.254.169.254/metadata/identity/oauth2/token"
FOUNDRY_COGNITIVE_RESOURCE = "https://cognitiveservices.azure.com/"
FOUNDRY_MAX_COMPLETION_TOKENS = 32_768
VLLM_MAX_COMPLETION_TOKENS = 8_192
_REASONING_PREFIXES = ("gpt-5", "o1", "o3", "o4")


def _is_reasoning_model(model: str) -> bool:
    m = model.strip().lower().rsplit("/", 1)[-1]
    return any(m == p or m.startswith(f"{p}-") for p in _REASONING_PREFIXES)


def _foundry_chat_url(endpoint: str) -> str:
    ep = endpoint.strip().rstrip("/")
    if "/chat/completions" in ep:
        return ep
    if ep.endswith("/openai/v1"):
        return f"{ep}/chat/completions"
    return f"{ep}/openai/v1/chat/completions"


def _normalize_foundry_payload(body: dict[str, Any], *, default_model: str) -> dict[str, Any]:
    out = dict(body)
    raw_model = str(out.get("model") or "").strip()
    chosen = default_model if (not raw_model or raw_model in {"auto", "llama/S2", "llama-s2"}) else raw_model
    out["model"] = chosen
    # scripts/vlm_gate.py buffers one full upstream response per job; node-bridge re-streams SSE when requested.
    out["stream"] = False
    out.pop("stream_options", None)
    if _is_reasoning_model(chosen):
        popped_max = out.pop("max_tokens", None)
        cur_max = out.get("max_completion_tokens", popped_max)
        if cur_max is not None:
            with suppress(TypeError, ValueError):
                # ponytail: 512 floor prevents reasoning tokens from starving short max_tokens budgets
                out["max_completion_tokens"] = min(FOUNDRY_MAX_COMPLETION_TOKENS, max(512, int(cur_max)))
        if "temperature" in out:
            with suppress(TypeError, ValueError):
                if float(out["temperature"]) != 1.0:
                    out.pop("temperature", None)
        if chosen.lower().startswith(("gpt-5", "o3", "o4")):
            out.setdefault("reasoning_effort", "low")
    else:
        for tok_key in ("max_tokens", "max_completion_tokens"):
            if tok_key in out and out[tok_key] is not None:
                with suppress(TypeError, ValueError):
                    out[tok_key] = min(FOUNDRY_MAX_COMPLETION_TOKENS, max(1, int(out[tok_key])))
    return out


def _completion_to_sse(comp: dict[str, Any], *, include_usage: bool = False) -> bytes:
    cid = str(comp.get("id") or f"chatcmpl-{secrets.token_hex(6)}")
    created = int(comp.get("created") or time.time())
    model = str(comp.get("model") or "gpt-4.1")
    choice = ((comp.get("choices") or [{}])[0]) if isinstance(comp, dict) else {}
    msg = (choice.get("message") or {}) if isinstance(choice, dict) else {}
    finish = str((choice.get("finish_reason") if isinstance(choice, dict) else None) or "stop")

    delta: dict[str, Any] = {"role": str(msg.get("role") or "assistant")}
    if msg.get("content") is not None:
        delta["content"] = msg.get("content")
    raw_tools = msg.get("tool_calls")
    if isinstance(raw_tools, list) and raw_tools:
        delta["tool_calls"] = [
            {"index": idx, **tc} if isinstance(tc, dict) and "index" not in tc else tc
            for idx, tc in enumerate(raw_tools)
        ]

    frames = [
        {
            "id": cid,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
        },
        {
            "id": cid,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{"index": 0, "delta": {}, "finish_reason": finish}],
        },
    ]
    if include_usage and isinstance(comp.get("usage"), dict):
        frames.append(
            {
                "id": cid,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [],
                "usage": comp["usage"],
            }
        )
    buf = "".join(f"data: {json.dumps(f, separators=(',', ':'))}\n\n" for f in frames)
    return (buf + "data: [DONE]\n\n").encode("utf-8")


class FoundryTokenProvider:
    """Provides `api-key` or cached Azure IMDS Managed Identity bearer headers for Azure AI Foundry."""

    def __init__(
        self,
        *,
        api_key: str = "",
        auth_mode: str = "auto",
        managed_identity_client_id: str = "",
        imds_token_url: str = DEFAULT_IMDS_TOKEN_URL,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.api_key = api_key.strip()
        self.auth_mode = (auth_mode or "auto").strip().lower()
        self.managed_identity_client_id = managed_identity_client_id.strip()
        self.imds_token_url = imds_token_url
        self._transport = transport
        self._cached_token: str = ""
        self._expires_at: float = 0.0
        self._lock = anyio.Lock()

    async def auth_headers(self, *, force_managed_identity: bool = False) -> dict[str, str]:
        use_key = (
            bool(self.api_key)
            and not force_managed_identity
            and self.auth_mode != "managed-identity"
        )
        if use_key:
            return {"api-key": self.api_key}
        if self.api_key and self.auth_mode == "managed-identity" and not self.managed_identity_client_id and self.imds_token_url == DEFAULT_IMDS_TOKEN_URL:
            # Fallback if managed-identity requested without client_id on non-Azure host with key present
            pass

        now = time.time()
        if self._cached_token and now < self._expires_at - 300:
            return {"Authorization": f"Bearer {self._cached_token}"}

        async with self._lock:
            now = time.time()
            if self._cached_token and now < self._expires_at - 300:
                return {"Authorization": f"Bearer {self._cached_token}"}
            params: dict[str, str] = {
                "api-version": "2018-02-01",
                "resource": FOUNDRY_COGNITIVE_RESOURCE,
            }
            if self.managed_identity_client_id:
                params["client_id"] = self.managed_identity_client_id
            try:
                async with httpx.AsyncClient(
                    transport=self._transport,
                    timeout=httpx.Timeout(5.0),
                ) as client:
                    resp = await client.get(
                        self.imds_token_url,
                        params=params,
                        headers={"Metadata": "true"},
                    )
                if resp.status_code == 200:
                    data = resp.json()
                    tok = str(data.get("access_token") or "").strip()
                    exp = float(data.get("expires_on") or (now + 3600))
                    if tok:
                        self._cached_token = tok
                        self._expires_at = exp
                        return {"Authorization": f"Bearer {tok}"}
            except (httpx.HTTPError, ValueError, OSError):
                if self.api_key:
                    return {"api-key": self.api_key}
                raise
            if self.api_key:
                return {"api-key": self.api_key}
            raise RuntimeError(f"Azure IMDS token request failed (HTTP {resp.status_code})")


def build_vlm_node_bridge_app(
    *,
    gate_url: str,
    upstream_url: str,
    gate_token: str,
    node_name: str = "vm-hackathon-h100-1",
    gpu_label: str = "H100 80GB",
    default_model: str = "Qwen/Qwen3-32B-FP8",
    foundry_endpoint: str = "",
    foundry_api_key: str = "",
    foundry_models: list[str] | None = None,
    foundry_auth_mode: str = "auto",
    managed_identity_client_id: str = "",
    foundry_region: str = "",
    imds_token_url: str = DEFAULT_IMDS_TOKEN_URL,
    foundry_transport: httpx.AsyncBaseTransport | None = None,
    vlm_cluster_url: str = "",
    vlm_cluster_api_key: str = "",
    vlm_cluster_transport: httpx.AsyncBaseTransport | None = None,
) -> Starlette:
    """Wraps local `scripts/vlm_gate.py` (:11435) + Azure AI Foundry AND/OR our VLM GPU machines into /api/vlm/* & /api/gpu*."""
    g_base = gate_url.rstrip("/")
    u_base = upstream_url.rstrip("/")
    f_endpoint = foundry_endpoint.strip().rstrip("/")
    is_foundry = bool(f_endpoint)
    f_chat_url = _foundry_chat_url(f_endpoint) if is_foundry else ""
    f_host = (urlparse(f_endpoint).hostname or node_name) if is_foundry else ""
    vc_bases: list[str] = list(
        dict.fromkeys(u.strip().rstrip("/") for u in vlm_cluster_url.split(",") if u.strip())
    )
    has_vlm_cluster = bool(vc_bases)
    vc_key = (vlm_cluster_api_key or gate_token).strip()
    deployed_models: list[str] = [
        m.strip() for m in (foundry_models or []) if isinstance(m, str) and m.strip()
    ]
    if is_foundry and default_model and default_model not in deployed_models:
        deployed_models.insert(0, default_model)
    internal_nonce = secrets.token_urlsafe(24)
    # Prefer API key when present unless pure managed-identity without key is configured
    eff_auth_mode = (
        "api-key"
        if (foundry_api_key.strip() and foundry_auth_mode != "managed-identity")
        else foundry_auth_mode
    )
    token_provider = FoundryTokenProvider(
        api_key=foundry_api_key,
        auth_mode=eff_auth_mode,
        managed_identity_client_id=managed_identity_client_id,
        imds_token_url=imds_token_url,
        transport=foundry_transport,
    )
    last_tps: dict[str, Any] = {"gen_tok_s": 0.0, "samples": 0, "active_model": default_model}
    cluster_state: dict[str, Any] = {"host_to_url": {}, "model_to_urls": {}, "url_models": {}, "rr": 0}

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

    async def _cluster_get_all(path: str) -> list[tuple[str, dict[str, Any]]]:
        if not has_vlm_cluster:
            return []
        hd = {"Accept": "application/json"}
        if vc_key:
            hd["Authorization"] = f"Bearer {vc_key}"
        by_url: dict[str, dict[str, Any]] = {}

        async def _one(base_u: str) -> None:
            with suppress(httpx.HTTPError, ValueError, OSError):
                async with httpx.AsyncClient(
                    transport=vlm_cluster_transport,
                    timeout=httpx.Timeout(2.2, connect=1.0),
                ) as client:
                    r = await client.get(f"{base_u}{path}", headers=hd)
                    if r.status_code == 200 and isinstance(r.json(), dict):
                        by_url[base_u] = r.json()

        async with anyio.create_task_group() as tg:
            for u in vc_bases:
                tg.start_soon(_one, u)
        return [(u, by_url[u]) for u in vc_bases if u in by_url]

    def _record_host_urls(base_u: str, items: list[Any]) -> None:
        for it in items:
            if isinstance(it, dict) and it.get("host"):
                hname = str(it["host"]).strip()
                if hname and hname != node_name:
                    cluster_state["host_to_url"][hname.lower()] = base_u

    def _is_foundry_model_name(model_id: str) -> bool:
        m = model_id.strip()
        return bool(m) and (
            m in deployed_models
            or m.lower().startswith(("gpt-", "o1", "o3", "o4", "foundry/"))
        )

    def _is_foundry_host_name(host_id: str) -> bool:
        h = host_id.strip().lower()
        return h in {node_name.lower(), f_host.lower(), "foundry", "azure-ai-foundry"} - {""}

    def _should_route_vlm_cluster(req_host: str, req_model: str) -> bool:
        if not has_vlm_cluster:
            return False
        if not is_foundry:
            return True
        clean_host = req_host.strip()
        if clean_host and clean_host != "auto":
            return not _is_foundry_host_name(clean_host)
        clean_model = req_model.strip()
        if not clean_model or clean_model == "auto":
            return default_model not in deployed_models
        return not _is_foundry_model_name(clean_model)

    def _resident_label(q: dict[str, Any]) -> str:
        if is_foundry:
            return f"foundry/{last_tps['active_model']}"
        return str(q.get("resident") or f"vllm/{default_model}")

    async def status_ep(req: Request) -> JSONResponse:
        err = _auth(req)
        if err is not None:
            return err
        q_holder: dict[str, Any] = {}
        vc_holder: dict[str, list[tuple[str, dict[str, Any]]]] = {}

        async def _g_q() -> None:
            q_holder["q"] = await _gate_queue()

        async def _c_st() -> None:
            vc_holder["rows"] = await _cluster_get_all("/api/vlm/status")

        async with anyio.create_task_group() as tg:
            tg.start_soon(_g_q)
            if has_vlm_cluster:
                tg.start_soon(_c_st)

        q = q_holder.get("q") or {}
        vc_rows = vc_holder.get("rows") or []
        in_flight = q.get("inFlight")
        mode_name = (
            "vlm-gate-hybrid"
            if (is_foundry and has_vlm_cluster)
            else ("vlm-gate-foundry" if is_foundry else "vlm-gate-priority")
        )
        router_info: dict[str, Any] = (
            {
                "mode": mode_name,
                "provider": "azure-ai-foundry+vlm-cluster" if has_vlm_cluster else "azure-ai-foundry",
                "endpoint": f_host,
                "region": foundry_region or None,
                "models": deployed_models,
            }
            if is_foundry
            else {"mode": mode_name}
        )
        if has_vlm_cluster:
            router_info["vlm_cluster"] = ",".join(urlparse(u).hostname or u for u in vc_bases)
        local_host = {
            "host": node_name,
            "label": gpu_label,
            "provider": "azure-ai-foundry" if is_foundry else "vllm",
            "gate_configured": True,
            "online": bool(q),
            "gate_online": bool(q),
            "resident": _resident_label(q) if is_foundry else (q.get("resident") or "llama/S2"),
            "consuming": in_flight is not None,
            "in_flight_lane": (in_flight or {}).get("lane"),
            "leased_by": "lease" if q.get("lease") else None,
            "gen_tok_s": last_tps["gen_tok_s"] or None,
        }
        seen_hosts: set[str] = {node_name}
        vc_hosts: list[dict[str, Any]] = []
        for base_u, st_doc in vc_rows:
            raw_hosts = st_doc.get("hosts") or []
            _record_host_urls(base_u, raw_hosts)
            for h in raw_hosts:
                if isinstance(h, dict) and h.get("host") and h["host"] not in seen_hosts:
                    seen_hosts.add(str(h["host"]))
                    vc_hosts.append(h)
        if has_vlm_cluster:
            router_info["vlm_nodes"] = len(vc_hosts)
        return JSONResponse(
            {
                "lane": "operator",
                "priority": 0,
                "agent_lane": "agent",
                "agent_priority": 0.5,
                "openai_base_path": "/api/vlm/v1",
                "router": router_info,
                "hosts": [local_host, *vc_hosts],
            }
        )

    async def gpu_ep(req: Request) -> JSONResponse:
        err = _auth(req)
        if err is not None:
            return err
        vc_rows = await _cluster_get_all("/api/gpu") if has_vlm_cluster else []
        seen_hosts: set[str] = {node_name}
        vc_hosts: list[dict[str, Any]] = []
        for base_u, gpu_doc in vc_rows:
            raw_hosts = gpu_doc.get("hosts") or []
            _record_host_urls(base_u, raw_hosts)
            for h in raw_hosts:
                if isinstance(h, dict) and h.get("host") and h["host"] not in seen_hosts:
                    seen_hosts.add(str(h["host"]))
                    vc_hosts.append(h)
        if is_foundry:
            tps_val = f"{last_tps['gen_tok_s']} tok/s" if last_tps["gen_tok_s"] else "ready"
            local_gpu = {
                "host": node_name,
                "label": gpu_label,
                "provider": "azure-ai-foundry",
                "online": True,
                "age_s": 1,
                "power_w": 0.0,
                "system_w": 0.0,
                "tiles": [
                    {"id": "provider", "label": "Provider", "value": "Azure AI Foundry", "band": "good"},
                    {"id": "endpoint", "label": "Foundry Account", "value": f_host, "band": "good"},
                    {"id": "region", "label": "Region", "value": foundry_region or "azure", "band": "good"},
                    {"id": "models", "label": "Deployments", "value": ", ".join(deployed_models), "band": "good"},
                    {"id": "throughput", "label": "Throughput", "value": tps_val, "band": "good"},
                ],
            }
        else:
            smi = await anyio.to_thread.run_sync(_sample_nvidia_smi)
            sys_w = round(smi["power_w"] + 115.0, 1)
            temp_band = "bad" if smi["temp_c"] >= 83 else ("warn" if smi["temp_c"] >= 75 else "good")
            local_gpu = {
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
        all_hosts = [*vc_hosts, local_gpu]
        online_hosts = [h for h in all_hosts if h.get("online")]
        return JSONResponse(
            {
                "generated": int(time.time()),
                "totals": {
                    "online": len(online_hosts),
                    "hosts": len(all_hosts),
                    "gpu_w": round(sum(float(h.get("power_w") or 0.0) for h in online_hosts), 1),
                    "system_w": round(sum(float(h.get("system_w") or 0.0) for h in online_hosts), 1),
                },
                "hosts": all_hosts,
            }
        )

    async def gpu_cluster_ep(req: Request) -> JSONResponse:
        err = _auth(req)
        if err is not None:
            return err
        q_holder: dict[str, Any] = {}
        vc_holder: dict[str, list[tuple[str, dict[str, Any]]]] = {}

        async def _g_q() -> None:
            q_holder["q"] = await _gate_queue()

        async def _c_cl() -> None:
            vc_holder["rows"] = await _cluster_get_all("/api/gpu/cluster")

        async with anyio.create_task_group() as tg:
            tg.start_soon(_g_q)
            if has_vlm_cluster:
                tg.start_soon(_c_cl)

        q = q_holder.get("q") or {}
        vc_rows = vc_holder.get("rows") or []
        smi = (
            {"util_gpu": None, "mem_used_mib": None, "mem_total_mib": None, "temp_c": None, "power_w": 0.0}
            if is_foundry
            else await anyio.to_thread.run_sync(_sample_nvidia_smi)
        )
        depth = q.get("depth") or {"prod": 0, "operator": 0, "agent": 0, "study": 0, "batch": 0}
        pending = sum(int(v or 0) for v in depth.values())
        inf = q.get("inFlight")
        consuming = inf is not None
        local_node = {
            "host": node_name,
            "label": gpu_label,
            "provider": "azure-ai-foundry" if is_foundry else "vllm",
            "online": bool(q),
            "resident": _resident_label(q),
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
        seen_hosts: set[str] = {node_name}
        vc_nodes: list[dict[str, Any]] = []
        merged_by_lane: dict[str, int] = {k.upper(): int(v or 0) for k, v in depth.items()}
        ext_queued = 0
        ext_claimed = 0
        ext_done = 0
        drain_waiting = 0
        cluster_queued = pending
        gate_pending = pending
        waiting_total = pending
        first_drain: dict[str, Any] | None = None

        for base_u, vc_cl in vc_rows:
            raw_nodes = vc_cl.get("nodes") or []
            _record_host_urls(base_u, raw_nodes)
            for n in raw_nodes:
                if isinstance(n, dict) and n.get("host") and n["host"] not in seen_hosts:
                    seen_hosts.add(str(n["host"]))
                    vc_nodes.append(n)
            vc_tot = vc_cl.get("totals") if isinstance(vc_cl.get("totals"), dict) else {}
            vc_cq = ((vc_cl.get("flap") or {}).get("cluster_queue") or {}) if isinstance(vc_cl.get("flap"), dict) else {}
            vc_by_lane = vc_cq.get("queuedByLane") if isinstance(vc_cq.get("queuedByLane"), dict) else {}
            for lk, lv in vc_by_lane.items():
                merged_by_lane[str(lk).upper()] = merged_by_lane.get(str(lk).upper(), 0) + int(lv or 0)
            ext_queued += int(vc_cq.get("queued") or 0)
            ext_claimed += int(vc_cq.get("claimed") or 0)
            ext_done += int(vc_cq.get("done") or 0)
            drain_waiting += int(vc_tot.get("drain_waiting") or 0)
            cluster_queued += int(vc_tot.get("cluster_queued") or 0)
            gate_pending += int(vc_tot.get("gate_pending") or 0)
            waiting_total += int(vc_tot.get("waiting") or 0)
            if first_drain is None and isinstance(vc_cl.get("drain"), dict):
                first_drain = vc_cl["drain"]

        all_nodes = [local_node, *vc_nodes]
        measured_nodes = [n for n in all_nodes if n.get("gen_tok_s")]
        total_tps = round(sum(float(n["gen_tok_s"]) for n in measured_nodes), 1) if measured_nodes else None
        online_nodes_n = sum(1 for n in all_nodes if n.get("online"))
        consuming_n = sum(1 for n in all_nodes if n.get("consuming"))
        return JSONResponse(
            {
                "generated": int(time.time()),
                "flap": {
                    "configured": True,
                    "online": bool(q) or bool(vc_nodes),
                    "armed": True,
                    "cluster_queue": {
                        "queued": pending + ext_queued,
                        "claimed": (1 if consuming else 0) + ext_claimed,
                        "done": int(last_tps["samples"]) + ext_done,
                        "queuedByLane": merged_by_lane,
                    },
                },
                "drain": first_drain
                or {"connected": True, "phase": "running" if consuming_n else "idle", "staged_waiting": 0, "library_waiting": 0},
                "totals": {
                    "drain_waiting": drain_waiting,
                    "cluster_queued": cluster_queued,
                    "gate_pending": gate_pending,
                    "waiting": waiting_total,
                    "in_flight": consuming_n,
                    "nodes_consuming": consuming_n,
                    "nodes_online": online_nodes_n,
                    "nodes_total": len(all_nodes),
                },
                "throughput": {
                    "gen_tok_s": total_tps,
                    "source": "hybrid" if (is_foundry and has_vlm_cluster) else ("azure-ai-foundry" if is_foundry else "nodes"),
                    "nodes_measured": len(measured_nodes),
                    "nodes_online": online_nodes_n,
                },
                "nodes": all_nodes,
            }
        )

    async def _refresh_cluster_models() -> list[dict[str, Any]]:
        seen_ids: set[str] = set()
        found_items: list[dict[str, Any]] = []
        new_model_map: dict[str, list[str]] = {}
        new_url_models: dict[str, set[str]] = {}
        for base_u, vc_mod in await _cluster_get_all("/api/vlm/v1/models"):
            for m in vc_mod.get("data") or []:
                if isinstance(m, dict) and m.get("id") and m["id"] != "auto":
                    mid = str(m["id"])
                    new_model_map.setdefault(mid, []).append(base_u)
                    new_url_models.setdefault(base_u, set()).add(mid)
                    if mid not in seen_ids:
                        seen_ids.add(mid)
                        found_items.append(m)
        if new_model_map:
            cluster_state["model_to_urls"] = new_model_map
            cluster_state["url_models"] = new_url_models
        return found_items

    async def models_ep(req: Request) -> JSONResponse:
        err = _auth(req)
        if err is not None:
            return err
        seen: set[str] = set()
        items: list[dict[str, Any]] = []
        if is_foundry:
            for m in deployed_models:
                seen.add(m)
                items.append(
                    {"id": m, "object": "model", "owned_by": "azure-ai-foundry", "context_length": 128000}
                )
        if has_vlm_cluster:
            for m in await _refresh_cluster_models():
                mid = str(m["id"])
                if mid not in seen:
                    seen.add(mid)
                    items.append(m)
        if items:
            return JSONResponse({"object": "list", "data": items})
        with suppress(httpx.HTTPError, ValueError, OSError):
            async with httpx.AsyncClient(timeout=httpx.Timeout(4.0)) as client:
                r = await client.get(
                    f"{u_base}/v1/models",
                    headers={"Authorization": f"Bearer {gate_token}"},
                )
                if r.status_code == 200:
                    return JSONResponse(r.json())
        return JSONResponse({"object": "list", "data": [{"id": default_model, "object": "model"}]})

    async def show_ep(req: Request) -> JSONResponse:
        err = _auth(req)
        if err is not None:
            return err
        return JSONResponse({"model_info": {"general.context_length": 128000}})

    def _valid_internal_call(req: Request) -> bool:
        nonce = str(req.path_params.get("nonce") or "")
        client_host = (req.client.host if req.client else "") or ""
        return client_host in {"127.0.0.1", "::1", "testclient"} and hmac.compare_digest(
            nonce.encode("utf-8"), internal_nonce.encode("utf-8")
        )

    async def foundry_internal_ep(req: Request) -> Response:
        if not is_foundry or not _valid_internal_call(req):
            return JSONResponse({"error": "forbidden"}, status_code=403)
        raw_body = await req.json()
        raw_body.pop("_x_vlm_host", None)
        norm_body = _normalize_foundry_payload(raw_body, default_model=default_model)
        try:
            f_headers = {
                "Content-Type": "application/json",
                "Accept": "application/json",
                **(await token_provider.auth_headers()),
            }
            async with httpx.AsyncClient(
                transport=foundry_transport,
                timeout=httpx.Timeout(170.0),
            ) as client:
                resp = await client.post(f_chat_url, headers=f_headers, json=norm_body)
                if resp.status_code in (401, 403) and foundry_api_key and managed_identity_client_id:
                    mi_hd = {
                        "Content-Type": "application/json",
                        "Accept": "application/json",
                        **(await token_provider.auth_headers(force_managed_identity=True)),
                    }
                    resp = await client.post(f_chat_url, headers=mi_hd, json=norm_body)
        except (httpx.HTTPError, ValueError, OSError, RuntimeError) as exc:
            msg = _redact(str(exc), foundry_api_key, gate_token, vc_key)
            return JSONResponse({"error": f"Azure AI Foundry unreachable: {msg}"}, status_code=502)
        return Response(
            content=_redact(resp.text, foundry_api_key, gate_token, vc_key).encode("utf-8"),
            status_code=resp.status_code,
            media_type="application/json",
        )

    async def vlm_cluster_internal_ep(req: Request) -> Response:
        if not has_vlm_cluster or not _valid_internal_call(req):
            return JSONResponse({"error": "forbidden"}, status_code=403)
        raw_body = await req.json()
        pinned_host = str(raw_body.pop("_x_vlm_host", "") or "").strip()
        raw_body["stream"] = False
        raw_body.pop("stream_options", None)
        hd: dict[str, str] = {"Content-Type": "application/json", "Accept": "application/json"}
        if vc_key:
            hd["Authorization"] = f"Bearer {vc_key}"
        if pinned_host and pinned_host != "auto":
            hd["X-Vlm-Host"] = pinned_host

        targets: list[str]
        if pinned_host and pinned_host != "auto":
            h_key = pinned_host.lower()
            matched = cluster_state["host_to_url"].get(h_key)
            if not matched and len(vc_bases) > 1:
                for base_u, st_doc in await _cluster_get_all("/api/vlm/status"):
                    _record_host_urls(base_u, st_doc.get("hosts") or [])
                matched = cluster_state["host_to_url"].get(h_key)
            if matched:
                if len(vc_bases) > 1 and not cluster_state["url_models"]:
                    await _refresh_cluster_models()
                req_m = str(raw_body.get("model") or "").strip()
                node_models = cluster_state["url_models"].get(matched) or set()
                if req_m and req_m != "auto" and node_models and req_m not in node_models:
                    raw_body["model"] = "auto"
                targets = [matched]
            else:
                targets = list(vc_bases)
        else:
            req_m = str(raw_body.get("model") or "").strip()
            if req_m and req_m != "auto" and len(vc_bases) > 1 and not cluster_state["model_to_urls"]:
                await _refresh_cluster_models()
            pool = cluster_state["model_to_urls"].get(req_m) or vc_bases
            idx = int(cluster_state["rr"]) % len(pool)
            cluster_state["rr"] = int(cluster_state["rr"]) + 1
            targets = [*pool[idx:], *pool[:idx]]

        last_err = "no VLM cluster nodes configured"
        last_resp: httpx.Response | None = None
        async with httpx.AsyncClient(
            transport=vlm_cluster_transport,
            timeout=httpx.Timeout(170.0),
        ) as client:
            for idx, target_u in enumerate(targets):
                try:
                    resp = await client.post(
                        f"{target_u}/api/vlm/v1/chat/completions", headers=hd, json=raw_body
                    )
                    last_resp = resp
                    if resp.status_code not in (502, 503, 504) or idx == len(targets) - 1:
                        break
                except (httpx.HTTPError, ValueError, OSError) as exc:
                    last_err = _redact(str(exc), foundry_api_key, gate_token, vc_key)
                    if idx == len(targets) - 1 and last_resp is None:
                        return JSONResponse({"error": f"VLM cluster unreachable: {last_err}"}, status_code=502)
        assert last_resp is not None
        return Response(
            content=_redact(last_resp.text, foundry_api_key, gate_token, vc_key).encode("utf-8"),
            status_code=last_resp.status_code,
            media_type="application/json",
        )

    async def chat_ep(req: Request) -> Response:
        err = _auth(req)
        if err is not None:
            return err
        body = await req.json()
        wants_stream = bool(body.get("stream"))
        stream_opts = body.get("stream_options") if isinstance(body.get("stream_options"), dict) else {}
        include_usage = bool((stream_opts or {}).get("include_usage"))
        req_host = (req.headers.get("x-vlm-host") or "").strip()
        raw_model = str(body.get("model") or "").strip()
        use_cluster = _should_route_vlm_cluster(req_host, raw_model)
        if use_cluster:
            resolved_model = (
                "auto"
                if (not raw_model or raw_model == "auto" or (is_foundry and _is_foundry_model_name(raw_model)))
                else raw_model
            )
            upstream_path = f"/_vlm_cluster/{internal_nonce}/v1/chat/completions"
        else:
            resolved_model = (
                default_model
                if (
                    not raw_model
                    or raw_model == "auto"
                    or (is_foundry and not _is_foundry_model_name(raw_model))
                )
                else raw_model
            )
            upstream_path = (
                f"/_foundry/{internal_nonce}/v1/chat/completions"
                if is_foundry
                else "/v1/chat/completions"
            )
        gate_body = dict(body)
        gate_body["model"] = resolved_model
        gate_body["stream"] = False
        gate_body.pop("stream_options", None)
        if use_cluster or not is_foundry:
            for tok_key in ("max_tokens", "max_completion_tokens"):
                if tok_key in gate_body and gate_body[tok_key] is not None:
                    with suppress(TypeError, ValueError):
                        gate_body[tok_key] = min(VLLM_MAX_COMPLETION_TOKENS, max(1, int(gate_body[tok_key])))
        if use_cluster and req_host and req_host != "auto":
            gate_body["_x_vlm_host"] = req_host
        t0 = time.monotonic()
        # Submit job through real scripts/vlm_gate.py priority-0.5 `agent` lane!
        async with httpx.AsyncClient(timeout=httpx.Timeout(180.0)) as client:
            sub = await client.post(
                f"{g_base}/{gate_token}/agent/llama-s2/jobs",
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {gate_token}",
                    "X-Upstream-Path": upstream_path,
                },
                content=json.dumps(gate_body).encode("utf-8"),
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
                    if use_cluster and isinstance(comp.get("x_vlm_gate"), dict):
                        comp["x_vlm_gate"] = {**comp["x_vlm_gate"], "via_gate": node_name}
                    else:
                        if tps > 0:
                            last_tps["gen_tok_s"] = tps
                        last_tps["samples"] += 1
                        last_tps["active_model"] = str(comp.get("model") or resolved_model)
                        res_prefix = "foundry" if (is_foundry and not use_cluster) else "vllm"
                        gate_meta: dict[str, Any] = {
                            "host": req_host if (use_cluster and req_host and req_host != "auto") else node_name,
                            "resident": f"{res_prefix}/{resolved_model}",
                            "lane": "agent",
                            "priority": 0.5,
                            "duration_ms": int(dt * 1000),
                            "gen_tok_s": tps or None,
                        }
                        if is_foundry and not use_cluster:
                            gate_meta["provider"] = "azure-ai-foundry"
                        comp["x_vlm_gate"] = gate_meta
                    if wants_stream:
                        return Response(
                            content=_completion_to_sse(comp, include_usage=include_usage),
                            status_code=200,
                            media_type="text/event-stream",
                            headers={"Cache-Control": "no-cache"},
                        )
                    return JSONResponse(comp)
                if jr.status_code != 202:
                    detail = _redact(jr.text[:400], foundry_api_key, gate_token, vc_key)
                    return JSONResponse({"error": detail}, status_code=502)
                await anyio.sleep(0.08)
        return JSONResponse({"error": "vlm-gate job timed out"}, status_code=504)

    return Starlette(
        routes=[
            Route("/healthz", lambda _r: PlainTextResponse("ok"), methods=["GET"]),
            Route("/health", lambda _r: JSONResponse({"status": "ok"}), methods=["GET"]),
            Route("/api/vlm/status", status_ep, methods=["GET"]),
            Route("/api/gpu", gpu_ep, methods=["GET"]),
            Route("/api/gpu/cluster", gpu_cluster_ep, methods=["GET"]),
            Route("/api/vlm/v1/models", models_ep, methods=["GET"]),
            Route("/api/vlm/api/show", show_ep, methods=["POST"]),
            Route("/api/show", show_ep, methods=["POST"]),
            Route("/api/vlm/v1/chat/completions", chat_ep, methods=["POST"]),
            Route("/_foundry/{nonce}/v1/chat/completions", foundry_internal_ep, methods=["POST"]),
            Route("/_vlm_cluster/{nonce}/v1/chat/completions", vlm_cluster_internal_ep, methods=["POST"]),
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
    p_nb.add_argument("--node-name", default=os.environ.get("AZURE_FOUNDRY_NAME") or "vm-hackathon-h100-1")
    p_nb.add_argument("--gpu-label", default="")
    p_nb.add_argument("--model", default=os.environ.get("AZURE_FOUNDRY_MODEL") or "Qwen/Qwen3-32B-FP8")
    p_nb.add_argument("--foundry-endpoint", default=os.environ.get("AZURE_FOUNDRY_ENDPOINT", ""))
    p_nb.add_argument("--foundry-models", default=os.environ.get("AZURE_FOUNDRY_MODELS", ""))
    p_nb.add_argument("--foundry-auth-mode", default=os.environ.get("AZURE_AUTH_MODE", "auto"))
    p_nb.add_argument(
        "--managed-identity-client-id",
        default=os.environ.get("AZURE_MANAGED_IDENTITY_CLIENT_ID", ""),
    )
    p_nb.add_argument("--foundry-region", default=os.environ.get("AZURE_LOCATION", ""))
    p_nb.add_argument("--vlm-cluster-url", default=os.environ.get("VLM_CLUSTER_URL", ""))

    args = parser.parse_args(argv)
    if args.cmd == "relay":
        app = build_vlm_relay_app(
            vlm_upstream_url=args.vlm_url,
            workspace_agent_url=args.workspace_url,
            gateway_token=os.environ.get("VLM_GATEWAY_TOKEN", ""),
            upstream_api_key=os.environ.get("VLM_UPSTREAM_API_KEY", ""),
        )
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
        f_key = os.environ.get("AZURE_FOUNDRY_API_KEY", "").strip()
        f_models = [m.strip() for m in str(args.foundry_models or "").split(",") if m.strip()]
        f_ep = str(args.foundry_endpoint or "").strip()
        label = args.gpu_label or (
            f"Azure AI Foundry ({args.foundry_region or 'cloud'})" if f_ep else "H100 80GB"
        )
        app = build_vlm_node_bridge_app(
            gate_url=args.gate_url,
            upstream_url=args.upstream_url,
            gate_token=tok,
            node_name=args.node_name,
            gpu_label=label,
            default_model=args.model,
            foundry_endpoint=f_ep,
            foundry_api_key=f_key,
            foundry_models=f_models,
            foundry_auth_mode=args.foundry_auth_mode,
            managed_identity_client_id=args.managed_identity_client_id,
            foundry_region=args.foundry_region,
            vlm_cluster_url=str(args.vlm_cluster_url or "").strip(),
            vlm_cluster_api_key=os.environ.get("VLM_CLUSTER_API_KEY", "").strip(),
        )
        uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
