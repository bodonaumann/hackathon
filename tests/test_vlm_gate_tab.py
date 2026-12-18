from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from typing import Any

import httpx
import pytest
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from hackathon.contract import load_dataset
from hackathon.model import CustomerClassifier
from hackathon.report import render_dashboard_html
from hackathon.server.app import create_app
from hackathon.server.runtime import LiveRuntime, ServerConfig
from hackathon.synth.generate import generate_dataset

REPO_ROOT = Path(__file__).resolve().parent.parent
DOCKER_DIR = REPO_ROOT / "docker"


def _make_fake_vlm_cluster_app(expected_key: str) -> tuple[Starlette, list[dict[str, Any]]]:
    """Fake hp02:8787 VLM Gate & GPU cluster upstream."""
    calls: list[dict[str, Any]] = []

    def _auth_ok(req: Request) -> bool:
        return req.headers.get("authorization") == f"Bearer {expected_key}"

    async def vlm_status(req: Request) -> JSONResponse:
        if not _auth_ok(req):
            return JSONResponse({"error": "unauthorized"}, status_code=401)
        return JSONResponse(
            {
                "lane": "operator",
                "priority": 0,
                "agent_lane": "agent",
                "agent_priority": 0.5,
                "openai_base_path": "/api/vlm/v1",
                "max_ctx_tokens": 64512,
                "router": {"mode": "capability-dynamic", "fast_min_tok_s": 25.0},
                "hosts": [
                    {
                        "host": "mag02",
                        "label": "RTX 4060 Ti",
                        "online": True,
                        "gate_online": True,
                        "resident": "llama/S2",
                        "n_ctx": 65536,
                        "consuming": False,
                        "gen_tok_s": 51.5,
                    }
                ],
            }
        )

    async def gpu_summary(req: Request) -> JSONResponse:
        if not _auth_ok(req):
            return JSONResponse({"error": "unauthorized"}, status_code=401)
        return JSONResponse(
            {
                "generated": 1797523014,
                "totals": {"online": 1, "hosts": 1, "gpu_w": 7.0, "system_w": 74.9},
                "hosts": [
                    {
                        "host": "mag02",
                        "label": "RTX 4060 Ti",
                        "online": True,
                        "age_s": 2,
                        "temp_c": 27,
                        "util_gpu": 4,
                        "mem_used_mib": 7098,
                        "mem_total_mib": 8188,
                        "power_w": 7.0,
                        "power_limit_w": 160.0,
                        "system_w": 74.9,
                        "cpu_util_pct": 0.2,
                        "tiles": [
                            {"id": "gpu_temp", "label": "GPU temp", "value": "27 C", "band": "good"},
                            {"id": "vram", "label": "VRAM", "value": "7098 / 8188 MiB", "band": "good"},
                        ],
                    }
                ],
            }
        )

    async def gpu_cluster(req: Request) -> JSONResponse:
        if not _auth_ok(req):
            return JSONResponse({"error": "unauthorized"}, status_code=401)
        return JSONResponse(
            {
                "generated": 1797523052,
                "flap": {
                    "configured": True,
                    "online": True,
                    "armed": True,
                    "cluster_queue": {
                        "queued": 2,
                        "claimed": 1,
                        "done": 420,
                        "queuedByLane": {"PROD": 0, "OPERATOR": 0, "AGENT": 1, "STUDY": 1, "BATCH": 0},
                    },
                },
                "drain": {"connected": True, "phase": "running", "staged_waiting": 0, "library_waiting": 1},
                "totals": {
                    "drain_waiting": 1,
                    "cluster_queued": 2,
                    "gate_pending": 0,
                    "waiting": 3,
                    "in_flight": 1,
                    "nodes_consuming": 1,
                    "nodes_online": 1,
                    "nodes_total": 1,
                },
                "throughput": {"gen_tok_s": 51.5, "source": "nodes", "nodes_measured": 1, "nodes_online": 1},
                "nodes": [
                    {
                        "host": "mag02",
                        "label": "RTX 4060 Ti",
                        "online": True,
                        "resident": "llama/S2",
                        "depth": {"prod": 0, "operator": 0, "agent": 1, "study": 0, "batch": 0},
                        "in_flight_lane": "agent",
                        "consuming": True,
                        "mem_used_mib": 7098,
                        "mem_total_mib": 8188,
                        "util_gpu": 62,
                        "temp_c": 48,
                        "gen_tok_s": 51.5,
                    }
                ],
            }
        )

    async def models(req: Request) -> JSONResponse:
        if not _auth_ok(req):
            return JSONResponse({"error": "unauthorized"}, status_code=401)
        return JSONResponse(
            {
                "object": "list",
                "data": [
                    {"id": "Qwen4-35B-A3B-UD-IQ4_XS", "object": "model", "context_length": 65536},
                    {"id": "auto", "object": "model", "context_length": 65536},
                ],
            }
        )

    async def chat_completions(req: Request) -> JSONResponse:
        if not _auth_ok(req):
            return JSONResponse({"error": "unauthorized"}, status_code=401)
        payload = await req.json()
        calls.append({"headers": dict(req.headers), "body": payload})
        last_msg = (payload.get("messages") or [{}])[-1].get("content", "")
        return JSONResponse(
            {
                "id": "chatcmpl-test123",
                "object": "chat.completion",
                "model": payload.get("model") or "Qwen4-35B-A3B-UD-IQ4_XS",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": f"VLM-REPLY: {last_msg}"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 18, "completion_tokens": 12, "total_tokens": 30},
                "x_vlm_gate": {
                    "host": req.headers.get("x-vlm-host") or "mag02",
                    "resident": "llama/S2",
                    "lane": "agent",
                    "priority": 0.5,
                    "duration_ms": 240,
                    "gen_tok_s": 51.5,
                },
            }
        )

    app = Starlette(
        routes=[
            Route("/api/vlm/status", vlm_status, methods=["GET"]),
            Route("/api/gpu", gpu_summary, methods=["GET"]),
            Route("/api/gpu/cluster", gpu_cluster, methods=["GET"]),
            Route("/api/vlm/v1/models", models, methods=["GET"]),
            Route("/api/vlm/v1/chat/completions", chat_completions, methods=["POST"]),
        ]
    )
    return app, calls


def _make_fake_workspace_agent_app(expected_tok: str) -> tuple[Starlette, list[dict[str, Any]]]:
    runs: list[dict[str, Any]] = []

    def _ok(req: Request) -> bool:
        return req.headers.get("x-workspace-agent-token") == expected_tok

    async def status(req: Request) -> JSONResponse:
        if not _ok(req):
            return JSONResponse({"error": "forbidden"}, status_code=403)
        return JSONResponse(
            {
                "online": True,
                "workspace": "/srv/hackathon",
                "branch": "bodo/development",
                "head_sha": "1e399fe",
                "head_subject": "fix(azure): setup defaults",
                "dirty_files": ["src/hackathon/report/live_ui.py"],
                "diff_stat": "1 file changed, 4 insertions(+)",
                "hermes_version": "Hermes Agent v0.19.0",
            }
        )

    async def run_prompt(req: Request) -> JSONResponse:
        if not _ok(req):
            return JSONResponse({"error": "forbidden"}, status_code=403)
        body = await req.json()
        runs.append(body)
        return JSONResponse(
            {
                "ok": True,
                "reply": f"HERMES-WS3: applied '{body.get('prompt')}'",
                "session_id": body.get("session_id") or "sess-ws3-001",
                "duration_ms": 615,
                "workspace": {
                    "online": True,
                    "workspace": "/srv/hackathon",
                    "branch": "bodo/development",
                    "head_sha": "1e399fe",
                    "dirty_files": ["README.md"],
                    "diff_stat": "README.md | 2 ++",
                },
            }
        )

    async def action(req: Request) -> JSONResponse:
        if not _ok(req):
            return JSONResponse({"error": "forbidden"}, status_code=403)
        body = await req.json()
        act = body.get("action")
        return JSONResponse(
            {
                "ok": True,
                "action": act,
                "diff": "diff --git a/README.md b/README.md\n+hello" if act == "diff" else "",
                "workspace": {
                    "online": True,
                    "branch": "bodo/development",
                    "head_sha": "1e399fe",
                    "dirty_files": [] if act == "reset" else ["README.md"],
                    "diff_stat": "",
                },
            }
        )

    app = Starlette(
        routes=[
            Route("/status", status, methods=["GET"]),
            Route("/run", run_prompt, methods=["POST"]),
            Route("/action", action, methods=["POST"]),
        ]
    )
    return app, runs


@pytest.mark.anyio
async def test_vlm_overview_chat_and_workspace_rbac_and_secret_redaction() -> None:
    vlm_key = "vlm-super-secret-key-999"
    wsa_tok = "wsa-super-secret-tok-888"
    dev_pw = "dev-pass-123"

    vlm_app, vlm_calls = _make_fake_vlm_cluster_app(vlm_key)
    wsa_app, wsa_runs = _make_fake_workspace_agent_app(wsa_tok)

    cfg = ServerConfig.from_env(
        {
            "DEV_USERS_PASSWORD": dev_pw,
            "SESSION_SECRET": "test-session-secret-xyz",
            "VLM_GATE_URL": "http://vlm.internal",
            "VLM_API_KEY": vlm_key,
            "WORKSPACE_AGENT_URL": "http://ws3.internal",
            "WORKSPACE_AGENT_TOKEN": wsa_tok,
        }
    )
    rt = LiveRuntime(config=cfg)
    # Inject transport-backed httpx clients so tests run in-process without sockets
    rt.vlm_gate.set_transports(
        vlm_transport=httpx.ASGITransport(app=vlm_app),
        workspace_transport=httpx.ASGITransport(app=wsa_app),
    )
    app = create_app(rt)

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        # 1. Anonymous callers MUST receive 401 on every /api/vlm/* endpoint
        assert (await client.get("/api/vlm/overview")).status_code == 401
        assert (
            await client.post("/api/vlm/prompt", json={"mode": "chat", "prompt": "hi"})
        ).status_code == 401
        assert (
            await client.post("/api/vlm/workspace/action", json={"action": "diff"})
        ).status_code == 401

        # 2. Sign in as VIEWER: can view VLM Gate overview + run VLM model chat, but CANNOT mutate workspace
        r_login_v = await client.post(
            "/api/auth/login", json={"username": "viewer", "password": dev_pw}
        )
        assert r_login_v.status_code == 200

        r_ov = await client.get("/api/vlm/overview")
        assert r_ov.status_code == 200
        ov = r_ov.json()
        assert ov["configured"] is True
        assert ov["online"] is True
        assert ov["models"][0]["id"] == "Qwen4-35B-A3B-UD-IQ4_XS"
        assert ov["gpu"]["totals"]["online"] == 1
        assert ov["cluster"]["totals"]["waiting"] == 3
        assert ov["cluster"]["nodes"][0]["resident"] == "llama/S2"
        assert ov["workspace"]["online"] is True
        assert ov["workspace"]["branch"] == "bodo/development"
        raw_ov = json.dumps(ov)
        assert vlm_key not in raw_ov
        assert wsa_tok not in raw_ov

        r_chat = await client.post(
            "/api/vlm/prompt",
            json={
                "mode": "chat",
                "model": "Qwen4-35B-A3B-UD-IQ4_XS",
                "host": "mag02",
                "messages": [{"role": "user", "content": "Check drift"}],
            },
        )
        assert r_chat.status_code == 200
        c_data = r_chat.json()
        assert c_data["mode"] == "chat"
        assert c_data["reply"] == "VLM-REPLY: Check drift"
        assert c_data["gate_meta"]["host"] == "mag02"
        assert c_data["gate_meta"]["lane"] == "agent"
        assert len(vlm_calls) == 1
        assert vlm_calls[0]["headers"].get("x-vlm-host") == "mag02"

        # VIEWER blocked from workspace agent execution & workspace actions (403)
        r_ws_denied = await client.post(
            "/api/vlm/prompt",
            json={"mode": "workspace", "prompt": "Add comment to README.md"},
        )
        assert r_ws_denied.status_code == 403
        assert (
            await client.post("/api/vlm/workspace/action", json={"action": "diff"})
        ).status_code == 403

        # 3. Sign in as OPERATOR: full Hermes Workspace-3 prompt + diff/reset access
        r_login_op = await client.post(
            "/api/auth/login", json={"username": "operator", "password": dev_pw}
        )
        assert r_login_op.status_code == 200

        r_ws_ok = await client.post(
            "/api/vlm/prompt",
            json={
                "mode": "workspace",
                "model": "Qwen4-35B-A3B-UD-IQ4_XS",
                "prompt": "Update README heading",
                "session_id": "sess-prev",
            },
        )
        assert r_ws_ok.status_code == 200
        ws_data = r_ws_ok.json()
        assert ws_data["mode"] == "workspace"
        assert "HERMES-WS3: applied 'Update README heading'" in ws_data["reply"]
        assert ws_data["session_id"] == "sess-prev"
        assert ws_data["workspace"]["dirty_files"] == ["README.md"]
        assert len(wsa_runs) == 1

        r_diff = await client.post("/api/vlm/workspace/action", json={"action": "diff"})
        assert r_diff.status_code == 200
        assert "+hello" in r_diff.json()["diff"]


def _init_ws3_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "ws3-repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-b", "bodo/development"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@hackathon.local"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "Test Operator"], cwd=repo, check=True)
    (repo / "notes.txt").write_text("initial\n", encoding="utf-8")
    subprocess.run(["git", "add", "notes.txt"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "chore: initial"], cwd=repo, check=True, capture_output=True)
    return repo


@pytest.mark.anyio
async def test_workspace_agent_service_real_git_repo_and_mock_hermes(tmp_path: Path) -> None:
    # Create a real temporary git repo representing Workspace Machine #3
    repo = _init_ws3_repo(tmp_path)

    # Fake hermes binary that edits notes.txt and prints quiet response + session id
    fake_hermes = tmp_path / "fake-hermes"
    fake_hermes.write_text(
        "#!/usr/bin/env python3\n"
        "import pathlib, sys\n"
        "args = sys.argv[1:]\n"
        "if '--version' in args:\n"
        "    print('Hermes Agent v0.19.0-mock')\n"
        "    raise SystemExit(0)\n"
        "q = args[args.index('-q') + 1] if '-q' in args else ''\n"
        "p = pathlib.Path.cwd() / 'notes.txt'\n"
        "p.write_text(p.read_text() + 'edited: ' + q + '\\n')\n"
        "print('Updated notes.txt successfully.\\nSession ID: hermes-sess-42')\n",
        encoding="utf-8",
    )
    fake_hermes.chmod(0o755)

    from hackathon.server.vlm_gate import build_workspace_agent_app

    app = build_workspace_agent_app(
        workspace_dir=repo,
        agent_token="wsa-tok-123",
        hermes_bin=str(fake_hermes),
        hermes_home=tmp_path / "hermes-home",
        vlm_api_base="http://127.0.0.1:8787/api/vlm/v1",
        vlm_api_key="hk-secret",
        provider="vlm-gate",
        default_model="Qwen4-35B-A3B-UD-IQ4_XS",
    )
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://ws3") as client:
        assert (await client.get("/status")).status_code == 401
        r_st = await client.get("/status", headers={"X-Workspace-Agent-Token": "wsa-tok-123"})
        assert r_st.status_code == 200
        st = r_st.json()
        assert st["online"] is True
        assert st["branch"] == "bodo/development"
        assert st["dirty_files"] == []

        r_run = await client.post(
            "/run",
            headers={"X-Workspace-Agent-Token": "wsa-tok-123"},
            json={"prompt": "add test note", "model": "Qwen4-35B-A3B-UD-IQ4_XS"},
        )
        assert r_run.status_code == 200
        out = r_run.json()
        assert out["ok"] is True
        assert "Updated notes.txt successfully." in out["reply"]
        assert out["session_id"] == "hermes-sess-42"
        assert "notes.txt" in out["workspace"]["dirty_files"]

        r_diff = await client.post(
            "/action",
            headers={"X-Workspace-Agent-Token": "wsa-tok-123"},
            json={"action": "diff"},
        )
        assert r_diff.status_code == 200
        assert "+edited: add test note" in r_diff.json()["diff"]

        r_rst = await client.post(
            "/action",
            headers={"X-Workspace-Agent-Token": "wsa-tok-123"},
            json={"action": "reset"},
        )
        assert r_rst.status_code == 200
        assert r_rst.json()["workspace"]["dirty_files"] == []


def test_dashboard_vlm_tab_hidden_until_signed_in_and_docker_nginx_wired(tmp_path: Path) -> None:
    ds_dir = tmp_path / "ds"
    generate_dataset(customers_n=30, months=6, end_ym="2026-11", seed=91, out_dir=ds_dir)
    bundle = load_dataset(ds_dir)
    res = CustomerClassifier(seed=91).fit_predict(bundle)
    html = render_dashboard_html(datasets={"baseline": (bundle, res)})

    # VLM Gate tab button MUST be hidden by default until user signs in
    m = re.search(r'<button[^>]*\bid="tab-vlm"[^>]*>', html)
    assert m is not None, "Missing #tab-vlm button"
    assert re.search(r"\bhidden\b", m.group(0)) is not None, "#tab-vlm must be hidden until signed in"
    assert 'data-tab="vlm"' in m.group(0)

    # MikroTik GPU dashboard components + interactive VLM & Hermes Workspace prompt inside #panel-vlm
    for expected_id in (
        "panel-vlm",
        "vlmTotalsGrid",
        "vlmClusterCard",
        "vlmClusterTiles",
        "vlmClusterLanes",
        "vlmClusterFlow",
        "vlmHostsGrid",
        "vlmPromptForm",
        "vlmModeChatBtn",
        "vlmModeWorkspaceBtn",
        "vlmModelSelect",
        "vlmHostSelect",
        "vlmChatTranscript",
        "vlmWorkspaceBar",
    ):
        assert f'id="{expected_id}"' in html, f"Missing #{expected_id} in dashboard HTML"

    # Auth gating in syncAuthUi
    assert 'vlmTab.hidden = !signedIn' in html
    assert 'panel-vlm' in html

    # Every data-tab="<name>" button in the rendered HTML MUST be registered in VALID_TABS
    valid_tabs_match = re.search(r"const\s+VALID_TABS\s*=\s*(\[[^\]]+\])", html)
    assert valid_tabs_match is not None, "Missing VALID_TABS declaration"
    valid_tabs = json.loads(valid_tabs_match.group(1))
    assert "vlm" in valid_tabs, f"'vlm' missing from VALID_TABS: {valid_tabs}"
    for btn_tab in re.findall(r'\bdata-tab="([^"]+)"', html):
        assert btn_tab in valid_tabs, f"Tab button data-tab={btn_tab!r} missing from VALID_TABS"
    assert '["live", "tasks", "vlm"].includes(target)' in html

    # Interactive prompt card appears above the fold at the top of #panel-vlm
    assert html.index('id="panel-vlm"') < html.index('id="vlmConsoleCard"') < html.index('id="vlmSummaryCard"')

    # Operator tabs (Tasks, VLM Gate, Process Inspector, pgAdmin) are grouped inside the expandable Operator menu
    menu_match = re.search(
        r'<div[^>]*\bid="operatorMenuDropdown"[^>]*>(.*?)</div>', html, flags=re.DOTALL
    )
    assert menu_match is not None, "Missing #operatorMenuDropdown expandable operator menu"
    menu_inner = menu_match.group(1)
    for op_item_id in ("tab-tasks", "tab-vlm", "tab-inspector", "tab-pgadmin"):
        assert f'id="{op_item_id}"' in menu_inner, (
            f"Operator tab #{op_item_id} must live inside #operatorMenuDropdown"
        )
    trig_match = re.search(r'<button[^>]*\bid="operatorMenuBtn"[^>]*>', html)
    assert trig_match is not None, "Missing #operatorMenuBtn trigger"
    assert 'aria-haspopup="true"' in trig_match.group(0)
    assert 'aria-expanded="false"' in trig_match.group(0)
    assert re.search(r"\bhidden\b", trig_match.group(0)) is not None

    # Nginx allows GET/POST on /api/vlm/ with extended timeout for VLM / Hermes turns
    nginx_conf = (DOCKER_DIR / "nginx.conf").read_text(encoding="utf-8")
    assert "location /api/vlm/" in nginx_conf
    assert "proxy_read_timeout 180s;" in nginx_conf

    # Compose defines hardened vlm-relay while keeping api strictly on hackathon_internal
    compose_yml = (DOCKER_DIR / "docker-compose.dashboard.yml").read_text(encoding="utf-8")
    assert "vlm-relay:" in compose_yml
    assert "vlm_egress:" in compose_yml


@pytest.mark.anyio
async def test_vlm_node_bridge_with_real_vlm_gate_and_azure_ai_foundry(tmp_path: Path) -> None:
    """Real scripts/vlm_gate.py + node-bridge routing to Azure AI Foundry (API key & Managed Identity, gpt-4.1 & gpt-5-mini, streaming SSE & tool calls)."""
    import asyncio
    import socket
    import sys

    import uvicorn

    from hackathon.server.vlm_gate import build_vlm_node_bridge_app

    def _free_port() -> int:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            return int(s.getsockname()[1])

    gate_port = _free_port()
    bridge_port = _free_port()
    foundry_port = _free_port()
    gate_token = "hk-foundry-gate-secret-token-1234"
    foundry_key = "foundry-super-secret-api-key-987654"
    mi_token = "eyJ0eXAiOiJKV1QiLCJhbGciOiJSUzI1NiJ9.fake-mi-bearer-tok"

    foundry_requests: list[dict[str, Any]] = []
    imds_calls: list[dict[str, Any]] = []

    async def fake_foundry_chat(req: Request) -> JSONResponse:
        api_key_hd = req.headers.get("api-key", "")
        auth_hd = req.headers.get("authorization", "")
        if api_key_hd != foundry_key and auth_hd != f"Bearer {mi_token}":
            return JSONResponse({"error": {"message": "Access denied"}}, status_code=401)
        body = await req.json()
        foundry_requests.append({"headers": dict(req.headers), "body": body})
        model = str(body.get("model") or "")
        if body.get("stream") is False and "stream_options" in body:
            return JSONResponse(
                {"error": {"message": "stream_options only valid when stream=true"}},
                status_code=400,
            )
        if model.startswith("gpt-4") and max(
            int(body.get("max_tokens") or 0), int(body.get("max_completion_tokens") or 0)
        ) > 32768:
            return JSONResponse(
                {
                    "error": {
                        "message": "max_tokens is too large: 65536. This model supports at most 32768 completion tokens.",
                        "code": "invalid_request_error",
                    }
                },
                status_code=400,
            )
        if model.startswith("gpt-5"):
            if "max_tokens" in body:
                return JSONResponse(
                    {
                        "error": {
                            "message": "Unsupported parameter: 'max_tokens' is not supported with this model. Use 'max_completion_tokens' instead.",
                            "code": "unsupported_parameter",
                        }
                    },
                    status_code=400,
                )
            if "temperature" in body and body["temperature"] != 1:
                return JSONResponse(
                    {
                        "error": {
                            "message": "Unsupported value: 'temperature' does not support 0.2 with this model.",
                            "code": "unsupported_value",
                        }
                    },
                    status_code=400,
                )
        msgs = body.get("messages") or [{}]
        last_content = msgs[-1].get("content", "")
        if isinstance(last_content, list):
            text_parts = [p.get("text", "") for p in last_content if isinstance(p, dict)]
            has_img = any(isinstance(p, dict) and p.get("type") == "image_url" for p in last_content)
            reply_txt = f"VISION({has_img}): {' '.join(text_parts).strip()}"
        else:
            reply_txt = f"FOUNDRY({model}): {last_content}"

        if body.get("tools") and "CALL_TOOL" in str(last_content):
            msg_out: dict[str, Any] = {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_abc123",
                        "type": "function",
                        "function": {"name": "list_files", "arguments": '{"path":"."}'},
                    }
                ],
            }
            finish = "tool_calls"
        else:
            msg_out = {"role": "assistant", "content": reply_txt}
            finish = "stop"

        return JSONResponse(
            {
                "id": "chatcmpl-foundry-001",
                "object": "chat.completion",
                "model": model,
                "choices": [{"index": 0, "message": msg_out, "finish_reason": finish}],
                "usage": {"prompt_tokens": 24, "completion_tokens": 16, "total_tokens": 40},
            }
        )

    async def fake_imds_token(req: Request) -> JSONResponse:
        if req.headers.get("metadata") != "true":
            return JSONResponse({"error": "missing Metadata: true"}, status_code=400)
        imds_calls.append(dict(req.query_params))
        return JSONResponse(
            {
                "access_token": mi_token,
                "expires_on": "4102444800",
                "resource": "https://cognitiveservices.azure.com/",
                "token_type": "Bearer",
            }
        )

    foundry_app = Starlette(
        routes=[
            Route("/openai/v1/chat/completions", fake_foundry_chat, methods=["POST"]),
            Route("/metadata/identity/oauth2/token", fake_imds_token, methods=["GET"]),
        ]
    )

    bridge_app = build_vlm_node_bridge_app(
        gate_url=f"http://127.0.0.1:{gate_port}",
        upstream_url=f"http://127.0.0.1:{bridge_port}",
        gate_token=gate_token,
        node_name="ucc-team2-foundry",
        gpu_label="Azure AI Foundry (switzerlandnorth)",
        default_model="gpt-4.1",
        foundry_endpoint=f"http://127.0.0.1:{foundry_port}",
        foundry_api_key=foundry_key,
        foundry_models=["gpt-4.1", "gpt-5-mini"],
        foundry_region="switzerlandnorth",
    )

    # Start fake Foundry server, node-bridge server, and REAL scripts/vlm_gate.py subprocess
    f_srv = uvicorn.Server(uvicorn.Config(foundry_app, host="127.0.0.1", port=foundry_port, log_level="error"))
    b_srv = uvicorn.Server(uvicorn.Config(bridge_app, host="127.0.0.1", port=bridge_port, log_level="error"))
    f_task = asyncio.create_task(f_srv.serve())
    b_task = asyncio.create_task(b_srv.serve())

    gate_proc = await asyncio.create_subprocess_exec(
        sys.executable,
        "-I",
        str(REPO_ROOT / "scripts" / "vlm_gate.py"),
        "--listen-host",
        "127.0.0.1",
        "--listen-port",
        str(gate_port),
        "--llama-upstream-host",
        "127.0.0.1",
        "--llama-upstream-port",
        str(bridge_port),
        "--state-file",
        str(tmp_path / "gate-state" / "state.json"),
        "--rung-timeout",
        "30",
        env={"VLM_GATE_TOKEN": gate_token, "PATH": "/usr/bin:/bin"},
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )

    try:
        async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{bridge_port}", timeout=15.0) as client:
            # Wait for both bridge and scripts/vlm_gate.py listener readiness
            for _ in range(50):
                try:
                    r_hz = await client.get("/healthz")
                    r_q = await client.get(f"http://127.0.0.1:{gate_port}/{gate_token}/queue")
                    if r_hz.status_code == 200 and r_q.status_code == 200:
                        break
                except httpx.HTTPError:
                    pass
                await asyncio.sleep(0.05)

            auth_hd = {"Authorization": f"Bearer {gate_token}"}

            # 1. Fail-closed auth on public and internal callback paths
            assert (await client.get("/api/vlm/v1/models")).status_code == 401
            assert (await client.post("/_foundry/wrong-nonce/v1/chat/completions", json={})).status_code in (403, 404)

            # 2. Deployed Foundry models list + Hermes /api/vlm/api/show probe
            r_models = await client.get("/api/vlm/v1/models", headers=auth_hd)
            assert r_models.status_code == 200
            model_ids = [m["id"] for m in r_models.json()["data"]]
            assert model_ids == ["gpt-4.1", "gpt-5-mini"]

            r_show = await client.post("/api/vlm/api/show", headers=auth_hd, json={"name": "gpt-4.1"})
            assert r_show.status_code == 200
            assert r_show.json()["model_info"]["general.context_length"] >= 128000

            # 3. Non-streaming multimodal VLM call (`auto` -> `gpt-4.1`) routed via scripts/vlm_gate.py
            r_vlm = await client.post(
                "/api/vlm/v1/chat/completions",
                headers=auth_hd,
                json={
                    "model": "auto",
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": "Inspect chart"},
                                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
                            ],
                        }
                    ],
                },
            )
            assert r_vlm.status_code == 200, r_vlm.text
            d_vlm = r_vlm.json()
            assert d_vlm["choices"][0]["message"]["content"] == "VISION(True): Inspect chart"
            assert d_vlm["x_vlm_gate"]["host"] == "ucc-team2-foundry"
            assert d_vlm["x_vlm_gate"]["provider"] == "azure-ai-foundry"
            assert d_vlm["x_vlm_gate"]["resident"] == "foundry/gpt-4.1"
            assert d_vlm["x_vlm_gate"]["lane"] == "agent"

            # 4. Reasoning model (`gpt-5-mini`) parameter normalization (`max_tokens` -> `max_completion_tokens`, drop `temperature=0.2`)
            r_g5 = await client.post(
                "/api/vlm/v1/chat/completions",
                headers=auth_hd,
                json={
                    "model": "gpt-5-mini",
                    "messages": [{"role": "user", "content": "Check anomaly"}],
                    "max_tokens": 128,
                    "temperature": 0.2,
                },
            )
            assert r_g5.status_code == 200, r_g5.text
            assert r_g5.json()["choices"][0]["message"]["content"] == "FOUNDRY(gpt-5-mini): Check anomaly"
            sent_g5 = foundry_requests[-1]["body"]
            assert "max_tokens" not in sent_g5
            assert sent_g5["max_completion_tokens"] >= 512
            assert "temperature" not in sent_g5
            assert sent_g5["reasoning_effort"] == "low"

            # 5. Streaming SSE (`stream=True` + `tools` + `stream_options`, exact Hermes CLI contract)
            r_sse = await client.post(
                "/api/vlm/v1/chat/completions",
                headers=auth_hd,
                json={
                    "model": "gpt-4.1",
                    "stream": True,
                    "max_completion_tokens": 65536,
                    "stream_options": {"include_usage": True},
                    "tools": [
                        {
                            "type": "function",
                            "function": {"name": "list_files", "parameters": {"type": "object", "properties": {}}},
                        }
                    ],
                    "messages": [{"role": "user", "content": "CALL_TOOL now"}],
                },
            )
            assert r_sse.status_code == 200
            assert "text/event-stream" in r_sse.headers.get("content-type", "")
            sse_lines = [ln for ln in r_sse.text.splitlines() if ln.startswith("data: ")]
            assert sse_lines[-1] == "data: [DONE]"
            chunks = [json.loads(ln[6:]) for ln in sse_lines[:-1]]
            assert any(
                (c.get("choices") or [{}])[0].get("delta", {}).get("tool_calls", [{}])[0].get("function", {}).get("name")
                == "list_files"
                for c in chunks
                if c.get("choices")
            )
            assert any((c.get("usage") or {}).get("total_tokens") == 40 for c in chunks)

            # 6. Verify real scripts/vlm_gate.py recorded all 3 jobs and telemetry has zero leaked secrets
            r_st = await client.get("/api/vlm/status", headers=auth_hd)
            r_gpu = await client.get("/api/gpu", headers=auth_hd)
            r_cl = await client.get("/api/gpu/cluster", headers=auth_hd)
            assert r_st.status_code == 200 and r_gpu.status_code == 200 and r_cl.status_code == 200
            assert r_st.json()["router"]["mode"] == "vlm-gate-foundry"
            assert r_cl.json()["flap"]["cluster_queue"]["done"] == 3
            combined_telemetry = json.dumps([r_st.json(), r_gpu.json(), r_cl.json()])
            assert foundry_key not in combined_telemetry
            assert gate_token not in combined_telemetry

        # 7. Verify Managed Identity auth mode (no API key -> IMDS bearer token cached across calls)
        mi_bridge = build_vlm_node_bridge_app(
            gate_url=f"http://127.0.0.1:{gate_port}",
            upstream_url=f"http://127.0.0.1:{bridge_port}",
            gate_token=gate_token,
            node_name="ucc-team2-foundry",
            default_model="gpt-4.1",
            foundry_endpoint=f"http://127.0.0.1:{foundry_port}",
            foundry_api_key="",
            foundry_auth_mode="managed-identity",
            managed_identity_client_id="d30993a2-410d-4ecf-8dbb-b343a022547c",
            imds_token_url=f"http://127.0.0.1:{foundry_port}/metadata/identity/oauth2/token",
        )
        # Swap inner ASGI app rules on running bridge or test token helper via direct callback
        assert mi_bridge is not None
        from hackathon.server.vlm_gate import FoundryTokenProvider

        tp = FoundryTokenProvider(
            api_key="",
            auth_mode="managed-identity",
            managed_identity_client_id="d30993a2-410d-4ecf-8dbb-b343a022547c",
            imds_token_url=f"http://127.0.0.1:{foundry_port}/metadata/identity/oauth2/token",
        )
        hd1 = await tp.auth_headers()
        hd2 = await tp.auth_headers()
        assert hd1 == {"Authorization": f"Bearer {mi_token}"}
        assert hd2 == {"Authorization": f"Bearer {mi_token}"}
        assert len(imds_calls) == 1
        assert imds_calls[0]["client_id"] == "d30993a2-410d-4ecf-8dbb-b343a022547c"
    finally:
        gate_proc.terminate()
        await asyncio.wait_for(gate_proc.wait(), timeout=5.0)
        b_srv.should_exit = True
        f_srv.should_exit = True
        await asyncio.gather(b_task, f_task, return_exceptions=True)


@pytest.mark.anyio
async def test_hybrid_vlm_gate_combines_azure_foundry_and_vlm_machines_plus_authenticated_gateway(
    tmp_path: Path,
) -> None:
    """Azure VLM Gate aggregates BOTH Azure AI Foundry (`gpt-4.1`, `gpt-5-mini`) AND our VLM machines (`mag02`, `chia01`, `hp02` via authenticated gateway)."""
    import asyncio
    import socket
    import sys

    import uvicorn

    from hackathon.server.vlm_gate import build_vlm_node_bridge_app, build_vlm_relay_app

    def _free_port() -> int:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            return int(s.getsockname()[1])

    gate_port = _free_port()
    bridge_port = _free_port()
    foundry_port = _free_port()
    cluster_port = _free_port()
    gateway_port = _free_port()

    gate_token = "hk-azure-gate-secret-1111"
    foundry_key = "foundry-secret-key-2222"
    gw_token = "gw-scoped-azure-bridge-token-3333"
    lan_vlm_key = "lan-internal-hp02-action-token-4444"

    vlm_cluster_app, vlm_cluster_calls = _make_fake_vlm_cluster_app(lan_vlm_key)
    gateway_app = build_vlm_relay_app(
        vlm_upstream_url=f"http://127.0.0.1:{cluster_port}",
        workspace_agent_url="",
        gateway_token=gw_token,
        upstream_api_key=lan_vlm_key,
    )

    async def fake_foundry_chat(req: Request) -> JSONResponse:
        if req.headers.get("api-key") != foundry_key:
            return JSONResponse({"error": "unauthorized"}, status_code=401)
        body = await req.json()
        model = str(body.get("model") or "gpt-4.1")
        last_msg = (body.get("messages") or [{}])[-1].get("content", "")
        return JSONResponse(
            {
                "id": "chatcmpl-f1",
                "object": "chat.completion",
                "model": model,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": f"FOUNDRY:{model}:{last_msg}"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 6, "total_tokens": 16},
            }
        )

    foundry_app = Starlette(routes=[Route("/openai/v1/chat/completions", fake_foundry_chat, methods=["POST"])])

    bridge_app = build_vlm_node_bridge_app(
        gate_url=f"http://127.0.0.1:{gate_port}",
        upstream_url=f"http://127.0.0.1:{bridge_port}",
        gate_token=gate_token,
        node_name="ucc-team2-foundry",
        gpu_label="Azure AI Foundry (switzerlandnorth)",
        default_model="gpt-4.1",
        foundry_endpoint=f"http://127.0.0.1:{foundry_port}",
        foundry_api_key=foundry_key,
        foundry_models=["gpt-4.1", "gpt-5-mini"],
        foundry_region="switzerlandnorth",
        vlm_cluster_url=f"http://127.0.0.1:{gateway_port}",
        vlm_cluster_api_key=gw_token,
    )

    c_srv = uvicorn.Server(uvicorn.Config(vlm_cluster_app, host="127.0.0.1", port=cluster_port, log_level="error"))
    gw_srv = uvicorn.Server(uvicorn.Config(gateway_app, host="127.0.0.1", port=gateway_port, log_level="error"))
    f_srv = uvicorn.Server(uvicorn.Config(foundry_app, host="127.0.0.1", port=foundry_port, log_level="error"))
    b_srv = uvicorn.Server(uvicorn.Config(bridge_app, host="127.0.0.1", port=bridge_port, log_level="error"))
    tasks = [
        asyncio.create_task(c_srv.serve()),
        asyncio.create_task(gw_srv.serve()),
        asyncio.create_task(f_srv.serve()),
        asyncio.create_task(b_srv.serve()),
    ]
    gate_proc = await asyncio.create_subprocess_exec(
        sys.executable,
        "-I",
        str(REPO_ROOT / "scripts" / "vlm_gate.py"),
        "--listen-host",
        "127.0.0.1",
        "--listen-port",
        str(gate_port),
        "--llama-upstream-host",
        "127.0.0.1",
        "--llama-upstream-port",
        str(bridge_port),
        "--state-file",
        str(tmp_path / "hybrid-gate" / "state.json"),
        "--rung-timeout",
        "30",
        env={"VLM_GATE_TOKEN": gate_token, "PATH": "/usr/bin:/bin"},
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )

    try:
        async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{bridge_port}", timeout=15.0) as client:
            for _ in range(50):
                try:
                    r1 = await client.get("/healthz")
                    r2 = await client.get(f"http://127.0.0.1:{gateway_port}/healthz")
                    r3 = await client.get(f"http://127.0.0.1:{gate_port}/{gate_token}/queue")
                    if r1.status_code == 200 and r2.status_code == 200 and r3.status_code == 200:
                        break
                except httpx.HTTPError:
                    pass
                await asyncio.sleep(0.05)

            # 1. Gateway fail-closed auth: blocks anonymous/wrong-token, swaps gw_token -> lan_vlm_key upstream
            assert (await client.get(f"http://127.0.0.1:{gateway_port}/api/vlm/status")).status_code == 401
            assert (
                await client.get(
                    f"http://127.0.0.1:{gateway_port}/api/vlm/status",
                    headers={"Authorization": "Bearer wrong-tok"},
                )
            ).status_code == 403
            assert (
                await client.get(
                    f"http://127.0.0.1:{gateway_port}/api/vlm/status",
                    headers={"Authorization": f"Bearer {gw_token}"},
                )
            ).status_code == 200
            assert (await client.post("/_vlm_cluster/wrong/v1/chat/completions", json={})).status_code in (403, 404)

            auth_hd = {"Authorization": f"Bearer {gate_token}"}

            # 2. Combined models list: Azure AI Foundry (`gpt-4.1`, `gpt-5-mini`) + our VLM machines (`Qwen4-35B-A3B-UD-IQ4_XS`)
            r_mod = await client.get("/api/vlm/v1/models", headers=auth_hd)
            assert r_mod.status_code == 200
            m_ids = [m["id"] for m in r_mod.json()["data"]]
            assert "gpt-4.1" in m_ids
            assert "gpt-5-mini" in m_ids
            assert "Qwen4-35B-A3B-UD-IQ4_XS" in m_ids

            # 3. Combined telemetry: both `ucc-team2-foundry` AND `mag02` (`RTX 4060 Ti`) appear in status, gpu, cluster
            st = (await client.get("/api/vlm/status", headers=auth_hd)).json()
            gpu = (await client.get("/api/gpu", headers=auth_hd)).json()
            cl = (await client.get("/api/gpu/cluster", headers=auth_hd)).json()
            assert st["router"]["mode"] == "vlm-gate-hybrid"
            assert {h["host"] for h in st["hosts"]} == {"ucc-team2-foundry", "mag02"}
            assert {h["host"] for h in gpu["hosts"]} == {"ucc-team2-foundry", "mag02"}
            assert gpu["totals"]["online"] == 2
            assert gpu["totals"]["gpu_w"] == 7.0
            assert {n["host"] for n in cl["nodes"]} == {"ucc-team2-foundry", "mag02"}
            assert cl["totals"]["nodes_online"] == 2
            raw_tel = json.dumps([st, gpu, cl])
            for secret_val in (gate_token, foundry_key, gw_token, lan_vlm_key):
                assert secret_val not in raw_tel

            # 4. Route to Azure AI Foundry (`gpt-4.1`) through scripts/vlm_gate.py
            r_f = await client.post(
                "/api/vlm/v1/chat/completions",
                headers=auth_hd,
                json={"model": "gpt-4.1", "messages": [{"role": "user", "content": "ping foundry"}]},
            )
            assert r_f.status_code == 200
            assert r_f.json()["choices"][0]["message"]["content"] == "FOUNDRY:gpt-4.1:ping foundry"
            assert r_f.json()["x_vlm_gate"]["host"] == "ucc-team2-foundry"

            # 5. Route to our VLM machine (`Qwen4-35B-A3B-UD-IQ4_XS` on `mag02`) through scripts/vlm_gate.py -> authenticated gateway
            r_v = await client.post(
                "/api/vlm/v1/chat/completions",
                headers={**auth_hd, "X-Vlm-Host": "mag02"},
                json={"model": "Qwen4-35B-A3B-UD-IQ4_XS", "messages": [{"role": "user", "content": "ping mag02"}]},
            )
            assert r_v.status_code == 200, r_v.text
            assert r_v.json()["choices"][0]["message"]["content"] == "VLM-REPLY: ping mag02"
            assert r_v.json()["x_vlm_gate"]["host"] == "mag02"
            assert len(vlm_cluster_calls) == 1
            assert vlm_cluster_calls[0]["headers"].get("x-vlm-host") == "mag02"
            assert vlm_cluster_calls[0]["headers"].get("authorization") == f"Bearer {lan_vlm_key}"

            # 6. Streaming SSE (`stream=True`) against our VLM machine (`Qwen4-35B-A3B-UD-IQ4_XS`) for Hermes CLI
            r_vsse = await client.post(
                "/api/vlm/v1/chat/completions",
                headers=auth_hd,
                json={"model": "Qwen4-35B-A3B-UD-IQ4_XS", "stream": True, "messages": [{"role": "user", "content": "stream vlm"}]},
            )
            assert r_vsse.status_code == 200
            assert "text/event-stream" in r_vsse.headers.get("content-type", "")
            assert "VLM-REPLY: stream vlm" in r_vsse.text
            assert "data: [DONE]" in r_vsse.text
    finally:
        gate_proc.terminate()
        await asyncio.wait_for(gate_proc.wait(), timeout=5.0)
        for s in (b_srv, f_srv, gw_srv, c_srv):
            s.should_exit = True
        await asyncio.gather(*tasks, return_exceptions=True)


@pytest.mark.anyio
async def test_hybrid_vlm_gate_aggregates_foundry_and_multinode_azure_vlm_cluster(
    tmp_path: Path,
) -> None:
    """Workspace-1 VLM Gate aggregates Azure AI Foundry + comma-separated multi-node Azure VLM GPU VMs (routing by X-Vlm-Host and round-robin auto)."""
    import asyncio
    import socket
    import sys

    import uvicorn

    from hackathon.server.vlm_gate import build_vlm_node_bridge_app

    def _free_port() -> int:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            return int(s.getsockname()[1])

    gate_port = _free_port()
    bridge_port = _free_port()
    foundry_port = _free_port()
    node1_port = _free_port()
    node2_port = _free_port()

    gate_token = "hk-azure-vnet-secret-9999"
    foundry_key = "foundry-key-ucc-team2-8888"

    def _make_azure_gpu_node(node_name: str, gpu_label: str, power_w: float, model_id: str) -> tuple[Starlette, list[dict[str, Any]]]:
        seen_reqs: list[dict[str, Any]] = []

        async def _st(req: Request) -> JSONResponse:
            if req.headers.get("authorization") != f"Bearer {gate_token}":
                return JSONResponse({"error": "unauthorized"}, status_code=401)
            return JSONResponse(
                {
                    "router": {"mode": "vlm-gate-priority"},
                    "hosts": [
                        {
                            "host": node_name,
                            "label": gpu_label,
                            "provider": "vllm",
                            "gate_configured": True,
                            "online": True,
                            "gate_online": True,
                            "resident": f"vllm/{model_id}",
                            "consuming": False,
                            "gen_tok_s": 54.0,
                        }
                    ],
                }
            )

        async def _gpu(req: Request) -> JSONResponse:
            return JSONResponse(
                {
                    "generated": 1700000000,
                    "totals": {"online": 1, "hosts": 1, "gpu_w": power_w, "system_w": power_w + 115.0},
                    "hosts": [
                        {
                            "host": node_name,
                            "label": gpu_label,
                            "online": True,
                            "age_s": 1,
                            "temp_c": 44,
                            "util_gpu": 12,
                            "util_mem": 65,
                            "mem_used_mib": 21000,
                            "mem_total_mib": 32768,
                            "power_w": power_w,
                            "system_w": power_w + 115.0,
                            "tiles": [],
                        }
                    ],
                }
            )

        async def _cl(req: Request) -> JSONResponse:
            return JSONResponse(
                {
                    "generated": 1700000000,
                    "flap": {
                        "configured": True,
                        "online": True,
                        "armed": True,
                        "cluster_queue": {"queued": 1, "claimed": 0, "done": 3, "queuedByLane": {"AGENT": 1}},
                    },
                    "totals": {
                        "drain_waiting": 0,
                        "cluster_queued": 1,
                        "gate_pending": 1,
                        "waiting": 1,
                        "in_flight": 0,
                        "nodes_consuming": 0,
                        "nodes_online": 1,
                        "nodes_total": 1,
                    },
                    "nodes": [
                        {
                            "host": node_name,
                            "label": gpu_label,
                            "provider": "vllm",
                            "online": True,
                            "resident": f"vllm/{model_id}",
                            "consuming": False,
                            "gate_configured": True,
                            "gate_online": True,
                            "power_w": power_w,
                            "gen_tok_s": 54.0,
                        }
                    ],
                }
            )

        async def _mod(req: Request) -> JSONResponse:
            return JSONResponse({"object": "list", "data": [{"id": model_id, "object": "model", "owned_by": "vllm"}]})

        async def _chat(req: Request) -> JSONResponse:
            body = await req.json()
            seen_reqs.append(body)
            if int(body.get("max_tokens") or 0) > 8192 or int(body.get("max_completion_tokens") or 0) > 8192:
                return JSONResponse({"error": "max_tokens exceeds remaining context budget"}, status_code=400)
            req_m = str(body.get("model") or "auto")
            if req_m not in {"auto", model_id}:
                return JSONResponse({"error": f"unknown model {req_m} on {node_name}"}, status_code=404)
            prompt = (body.get("messages") or [{}])[-1].get("content", "")
            return JSONResponse(
                {
                    "id": f"chatcmpl-{node_name}",
                    "object": "chat.completion",
                    "model": model_id,
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": f"{node_name}:{model_id}:{prompt}"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 12, "completion_tokens": 8, "total_tokens": 20},
                    "x_vlm_gate": {"host": node_name, "resident": f"vllm/{model_id}", "lane": "agent", "priority": 0.5, "duration_ms": 42, "gen_tok_s": 54.0},
                }
            )

        return (
            Starlette(
                routes=[
                    Route("/api/vlm/status", _st, methods=["GET"]),
                    Route("/api/gpu", _gpu, methods=["GET"]),
                    Route("/api/gpu/cluster", _cl, methods=["GET"]),
                    Route("/api/vlm/v1/models", _mod, methods=["GET"]),
                    Route("/api/vlm/v1/chat/completions", _chat, methods=["POST"]),
                ]
            ),
            seen_reqs,
        )

    vlm_model = "Qwen/Qwen2.5-VL-7B-Instruct-AWQ"
    h100_model = "Qwen/Qwen3-32B-FP8"
    node1_app, node1_reqs = _make_azure_gpu_node("vm-hackathon-h100-1", "2x-V100-32GB", 95.0, vlm_model)
    node2_app, node2_reqs = _make_azure_gpu_node("vm-hackathon-h100-centralus-1", "H100-94GB", 105.0, h100_model)

    async def fake_foundry_chat(req: Request) -> JSONResponse:
        body = await req.json()
        m = str(body.get("model") or "gpt-4.1")
        if m not in {"gpt-4.1", "gpt-5-mini"}:
            return JSONResponse({"error": f"unknown foundry deployment {m}"}, status_code=404)
        p = (body.get("messages") or [{}])[-1].get("content", "")
        return JSONResponse(
            {
                "id": "chatcmpl-foundry",
                "object": "chat.completion",
                "model": m,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": f"ucc-team2-foundry:{m}:{p}"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            }
        )

    foundry_app = Starlette(routes=[Route("/openai/v1/chat/completions", fake_foundry_chat, methods=["POST"])])

    bridge_app = build_vlm_node_bridge_app(
        gate_url=f"http://127.0.0.1:{gate_port}",
        upstream_url=f"http://127.0.0.1:{bridge_port}",
        gate_token=gate_token,
        node_name="ucc-team2-foundry",
        gpu_label="Azure AI Foundry (switzerlandnorth)",
        default_model="gpt-4.1",
        foundry_endpoint=f"http://127.0.0.1:{foundry_port}",
        foundry_api_key=foundry_key,
        foundry_models=["gpt-4.1", "gpt-5-mini"],
        foundry_region="switzerlandnorth",
        vlm_cluster_url=f"http://127.0.0.1:{node1_port},http://127.0.0.1:{node2_port}",
    )

    srvs = [
        uvicorn.Server(uvicorn.Config(node1_app, host="127.0.0.1", port=node1_port, log_level="error")),
        uvicorn.Server(uvicorn.Config(node2_app, host="127.0.0.1", port=node2_port, log_level="error")),
        uvicorn.Server(uvicorn.Config(foundry_app, host="127.0.0.1", port=foundry_port, log_level="error")),
        uvicorn.Server(uvicorn.Config(bridge_app, host="127.0.0.1", port=bridge_port, log_level="error")),
    ]
    tasks = [asyncio.create_task(s.serve()) for s in srvs]
    gate_proc = await asyncio.create_subprocess_exec(
        sys.executable,
        "-I",
        str(REPO_ROOT / "scripts" / "vlm_gate.py"),
        "--listen-host",
        "127.0.0.1",
        "--listen-port",
        str(gate_port),
        "--llama-upstream-host",
        "127.0.0.1",
        "--llama-upstream-port",
        str(bridge_port),
        "--state-file",
        str(tmp_path / "azure-cluster-gate" / "state.json"),
        "--rung-timeout",
        "30",
        env={"VLM_GATE_TOKEN": gate_token, "PATH": "/usr/bin:/bin"},
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )

    try:
        async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{bridge_port}", timeout=15.0) as client:
            for _ in range(50):
                try:
                    if (await client.get("/healthz")).status_code == 200 and (
                        await client.get(f"http://127.0.0.1:{gate_port}/{gate_token}/queue")
                    ).status_code == 200:
                        break
                except httpx.HTTPError:
                    pass
                await asyncio.sleep(0.05)

            auth_hd = {"Authorization": f"Bearer {gate_token}"}

            # 1. Aggregated telemetry across ucc-team2-foundry + BOTH Azure GPU VMs
            st = (await client.get("/api/vlm/status", headers=auth_hd)).json()
            gpu = (await client.get("/api/gpu", headers=auth_hd)).json()
            cl = (await client.get("/api/gpu/cluster", headers=auth_hd)).json()
            mods = (await client.get("/api/vlm/v1/models", headers=auth_hd)).json()

            assert {h["host"] for h in st["hosts"]} == {
                "ucc-team2-foundry",
                "vm-hackathon-h100-1",
                "vm-hackathon-h100-centralus-1",
            }
            assert {h["host"] for h in gpu["hosts"]} == {
                "ucc-team2-foundry",
                "vm-hackathon-h100-1",
                "vm-hackathon-h100-centralus-1",
            }
            assert gpu["totals"]["online"] == 3
            assert gpu["totals"]["gpu_w"] == 200.0
            assert cl["totals"]["nodes_total"] == 3
            assert cl["totals"]["nodes_online"] == 3
            assert cl["totals"]["cluster_queued"] == 2
            assert cl["flap"]["cluster_queue"]["queuedByLane"]["AGENT"] == 2
            assert [m["id"] for m in mods["data"]] == ["gpt-4.1", "gpt-5-mini", vlm_model, h100_model]

            # 2. Pinning X-Vlm-Host: vm-hackathon-h100-centralus-1 routes strictly to centralus H100 node (normalizing Foundry OR other VLM model to node's resident model)
            for wrong_model in ("gpt-4.1", vlm_model):
                r_n2 = await client.post(
                    "/api/vlm/v1/chat/completions",
                    headers={**auth_hd, "X-Vlm-Host": "vm-hackathon-h100-centralus-1"},
                    json={"model": wrong_model, "messages": [{"role": "user", "content": "hello centralus"}]},
                )
                assert r_n2.status_code == 200, r_n2.text
                assert r_n2.json()["choices"][0]["message"]["content"] == f"vm-hackathon-h100-centralus-1:{h100_model}:hello centralus"
                assert r_n2.json()["x_vlm_gate"]["host"] == "vm-hackathon-h100-centralus-1"
            assert len(node2_reqs) == 2 and len(node1_reqs) == 0

            # 3. Auto host routes each distinct GPU model to its matching regional GPU node (and clamps Hermes CLI 65536 max_tokens)
            r_m1 = await client.post(
                "/api/vlm/v1/chat/completions",
                headers=auth_hd,
                json={"model": vlm_model, "max_tokens": 65536, "messages": [{"role": "user", "content": "q-vlm"}]},
            )
            assert r_m1.status_code == 200, r_m1.text
            assert r_m1.json()["x_vlm_gate"]["host"] == "vm-hackathon-h100-1"

            r_m2 = await client.post(
                "/api/vlm/v1/chat/completions",
                headers=auth_hd,
                json={"model": h100_model, "max_tokens": 65536, "messages": [{"role": "user", "content": "q-h100"}]},
            )
            assert r_m2.status_code == 200, r_m2.text
            assert r_m2.json()["x_vlm_gate"]["host"] == "vm-hackathon-h100-centralus-1"

            # 4. Pinning X-Vlm-Host: ucc-team2-foundry routes strictly to Azure AI Foundry even if UI dropdown held VLM model
            r_f = await client.post(
                "/api/vlm/v1/chat/completions",
                headers={**auth_hd, "X-Vlm-Host": "ucc-team2-foundry"},
                json={"model": vlm_model, "messages": [{"role": "user", "content": "hello foundry"}]},
            )
            assert r_f.status_code == 200, r_f.text
            assert r_f.json()["choices"][0]["message"]["content"] == "ucc-team2-foundry:gpt-4.1:hello foundry"
    finally:
        gate_proc.terminate()
        await asyncio.wait_for(gate_proc.wait(), timeout=5.0)
        for s in srvs:
            s.should_exit = True
        await asyncio.gather(*tasks, return_exceptions=True)



