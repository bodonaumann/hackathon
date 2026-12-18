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
