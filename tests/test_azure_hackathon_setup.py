from __future__ import annotations

import base64
import json
import os
import shutil
import stat
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SETUP_SH = REPO_ROOT / "scripts" / "azure-hackathon-setup.sh"
WIN_PS1 = REPO_ROOT / "scripts" / "setup-windows-hermes.ps1"
STANDALONE_COMPOSE = REPO_ROOT / "docker" / "docker-compose.standalone.yml"
DASHBOARD_COMPOSE = REPO_ROOT / "docker" / "docker-compose.dashboard.yml"


def _make_mock_az(tmp_path: Path) -> tuple[Path, Path, Path]:
    """Create a stateful fake `az` binary that records every call and captures custom-data."""
    log_path = tmp_path / "az-calls.jsonl"
    ci_dir = tmp_path / "captured-cloud-init"
    ci_dir.mkdir()
    mock_az = tmp_path / "mock-az"
    mock_az.write_text(
        f"""#!/usr/bin/env python3
import json, os, shutil, sys
from pathlib import Path

log_path = Path({str(log_path)!r})
ci_dir = Path({str(ci_dir)!r})
args = sys.argv[1:]

# Capture --custom-data @<file> before the temp file is cleaned up
for i, tok in enumerate(args):
    if tok == "--custom-data" and i + 1 < len(args) and args[i + 1].startswith("@"):
        src = Path(args[i + 1][1:])
        vm_name = "unknown"
        if "--name" in args:
            vm_name = args[args.index("--name") + 1]
        if src.is_file():
            shutil.copyfile(src, ci_dir / f"{{vm_name}}.sh")

rec = {{"args": args, "azure_config_dir": os.environ.get("AZURE_CONFIG_DIR", "")}}
with log_path.open("a", encoding="utf-8") as fh:
    fh.write(json.dumps(rec) + "\\n")

cmd = " ".join(args[:3])
if args[:2] == ["account", "show"]:
    print(json.dumps({{"id": "sub-1111", "tenantId": "tenant-2222"}}))
elif args[:3] == ["ad", "sp", "create-for-rbac"]:
    print(json.dumps({{"appId": "sp-client-3333", "password": "sp-secret-4444", "tenant": "tenant-2222"}}))
elif args[:2] == ["vm", "list-usage"]:
    print(json.dumps([{{"name": {{"value": "standardNCadsH100v5Family"}}, "currentValue": 0, "limit": 80}}]))
elif args[:2] == ["vm", "list-ip-addresses"]:
    vm_name = args[args.index("--name") + 1]
    if vm_name.startswith("vm-hackathon-h100-"):
        idx = int(vm_name.rsplit("-", 1)[-1])
        print(f"10.42.1.{{9 + idx}}")
    elif vm_name == "vm-hackathon-workspace":
        print("20.10.20.30")
    elif vm_name == "vm-hackathon-web":
        print("20.10.20.40")
""",
        encoding="utf-8",
    )
    mock_az.chmod(0o755)
    return mock_az, log_path, ci_dir


def test_shell_syntax_and_shellcheck() -> None:
    res = subprocess.run(
        ["bash", "-n", str(SETUP_SH)], check=False, capture_output=True, text=True
    )
    assert res.returncode == 0, res.stderr

    sc = shutil.which("shellcheck") or str(Path.home() / ".local" / "bin" / "shellcheck")
    if Path(sc).is_file():
        sc_res = subprocess.run([sc, str(SETUP_SH)], check=False, capture_output=True, text=True)
        assert sc_res.returncode == 0, sc_res.stdout + sc_res.stderr


def test_dry_run_all_mutates_nothing(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    mock_az, log_path, _ = _make_mock_az(tmp_path)
    env = {**os.environ, "AZ_BIN": str(mock_az)}

    res = subprocess.run(
        [
            "bash",
            str(SETUP_SH),
            "all",
            "--dry-run",
            "--state-dir",
            str(state_dir),
            "--h100-count",
            "2",
            "--with-web",
            "--web-domain",
            "hack.example.com",
        ],
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, res.stderr
    assert not state_dir.exists()
    assert not log_path.exists()
    combined = res.stdout + res.stderr
    assert "vm-hackathon-h100-1" in combined
    assert "vm-hackathon-h100-2" in combined
    assert "vm-hackathon-workspace" in combined
    assert "vm-hackathon-web" in combined


def test_full_lifecycle_init_key_provision_scale_teardown(tmp_path: Path) -> None:
    state_dir = tmp_path / "azure-state"
    mock_az, log_path, ci_dir = _make_mock_az(tmp_path)
    env = {**os.environ, "AZ_BIN": str(mock_az)}

    # 1. init-key (admin login -> creates RG + scoped SP + SSH key + LLM key)
    r_init = subprocess.run(
        [
            "bash",
            str(SETUP_SH),
            "init-key",
            "--state-dir",
            str(state_dir),
            "--rg",
            "rg-test-hack",
            "--location",
            "swedencentral",
        ],
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )
    assert r_init.returncode == 0, r_init.stdout + r_init.stderr

    env_file = state_dir / "azure.env"
    ssh_key = state_dir / "hackathon_ed25519"
    assert env_file.is_file()
    assert ssh_key.is_file()
    assert stat.S_IMODE(env_file.stat().st_mode) == 0o600
    assert stat.S_IMODE(ssh_key.stat().st_mode) == 0o600

    env_text = env_file.read_text(encoding="utf-8")
    assert "AZURE_CLIENT_ID=sp-client-3333" in env_text
    assert "AZURE_CLIENT_SECRET=sp-secret-4444" in env_text
    assert "AZURE_RESOURCE_GROUP=rg-test-hack" in env_text
    assert "HACKATHON_LLM_API_KEY=hk-" in env_text

    # 2. provision (strictly SP API key -> 2 H100s + Workspace + Web VM + Windows handoff)
    r_prov = subprocess.run(
        [
            "bash",
            str(SETUP_SH),
            "provision",
            "--state-dir",
            str(state_dir),
            "--h100-count",
            "2",
            "--h100-sku",
            "Standard_NCC40ads_H100_v5",
            "--spot",
            "--model",
            "Qwen/Qwen3-32B-FP8",
            "--with-web",
            "--web-domain",
            "demo.example.com",
            "--allowed-cidr",
            "203.0.113.5/32",
        ],
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )
    assert r_prov.returncode == 0, r_prov.stdout + r_prov.stderr

    calls = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]

    # Verify SP login happened in an isolated AZURE_CONFIG_DIR and all VM creates ran inside it
    vm_creates = [c for c in calls if c["args"][:2] == ["vm", "create"]]
    assert len(vm_creates) == 4  # 2 H100 + 1 workspace + 1 web
    for c in vm_creates:
        assert c["azure_config_dir"], "VM create must run inside isolated SP AZURE_CONFIG_DIR"

    # Verify H100 VMs have NO public IP and Confidential + Spot flags applied
    h100_creates = [
        c for c in vm_creates if c["args"][c["args"].index("--name") + 1].startswith("vm-hackathon-h100-")
    ]
    assert len(h100_creates) == 2
    for c in h100_creates:
        assert "--public-ip-address" in c["args"]
        assert c["args"][c["args"].index("--public-ip-address") + 1] == ""
        assert "--security-type" in c["args"]
        assert "ConfidentialVM" in c["args"]
        assert "--priority" in c["args"]
        assert "Spot" in c["args"]

    # Verify NSG blocks Internet -> port 8000 on nsg-h100
    nsg_rules = [c["args"] for c in calls if c["args"][:4] == ["network", "nsg", "rule", "create"]]
    assert any(
        "nsg-h100" in r and "deny-vllm-internet" in r and "Deny" in r and "8000" in r
        for r in nsg_rules
    )

    # Verify captured cloud-init scripts parse cleanly and wire H100 -> Workspace -> Hermes -> Web
    for vm_name in ("vm-hackathon-h100-1", "vm-hackathon-h100-2", "vm-hackathon-workspace", "vm-hackathon-web"):
        ci_script = ci_dir / f"{vm_name}.sh"
        assert ci_script.is_file(), f"missing captured cloud-init for {vm_name}"
        chk = subprocess.run(
            ["bash", "-n", str(ci_script)], check=False, capture_output=True, text=True
        )
        assert chk.returncode == 0, f"{vm_name} cloud-init syntax error: {chk.stderr}"

    ws_ci = (ci_dir / "vm-hackathon-workspace.sh").read_text(encoding="utf-8")
    assert "server 10.42.1.10:8000" in ws_ci
    assert "server 10.42.1.11:8000" in ws_ci
    assert "hermes-agent" in ws_ci
    assert "provider: h100-cluster" in ws_ci
    assert "transport: chat_completions" in ws_ci

    web_ci = (ci_dir / "vm-hackathon-web.sh").read_text(encoding="utf-8")
    assert "scripts/build_site.py" in web_ci
    assert "docker-compose.standalone.yml" in web_ci
    assert "WEB_SITE_ADDRESS=demo.example.com" in web_ci

    # Verify team handoff files written outside git with tight permissions
    endpoints = json.loads((state_dir / "team-handoff" / "endpoints.json").read_text(encoding="utf-8"))
    assert endpoints["workspace_public_ip"] == "20.10.20.30"
    assert endpoints["h100_private_ips"] == ["10.42.1.10", "10.42.1.11"]
    assert endpoints["web_public_ip"] == "20.10.20.40"
    assert endpoints["web_url"] == "https://demo.example.com"
    win_connect = (state_dir / "team-handoff" / "connect-windows.ps1").read_text(encoding="utf-8")
    assert '-WorkspaceHost "20.10.20.30"' in win_connect
    assert '-ModelId "Qwen/Qwen3-32B-FP8"' in win_connect

    # 3. scale-h100 -> 3 nodes + refreshes nginx upstream via az vm run-command invoke
    r_scale = subprocess.run(
        [
            "bash",
            str(SETUP_SH),
            "scale-h100",
            "--state-dir",
            str(state_dir),
            "--h100-count",
            "3",
        ],
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )
    assert r_scale.returncode == 0, r_scale.stdout + r_scale.stderr
    all_calls = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    run_cmds = [c["args"] for c in all_calls if c["args"][:3] == ["vm", "run-command", "invoke"]]
    assert len(run_cmds) == 1
    script_arg = run_cmds[0][run_cmds[0].index("--scripts") + 1]
    b64_chunk = script_arg.split("'")[3]
    decoded_nginx = base64.b64decode(b64_chunk).decode("utf-8")
    assert "server 10.42.1.10:8000" in decoded_nginx
    assert "server 10.42.1.11:8000" in decoded_nginx
    assert "server 10.42.1.12:8000" in decoded_nginx

    # 4. teardown -> deletes RG via SP
    r_down = subprocess.run(
        ["bash", str(SETUP_SH), "teardown", "--state-dir", str(state_dir)],
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )
    assert r_down.returncode == 0, r_down.stdout + r_down.stderr
    final_calls = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    assert any(
        c["args"][:2] == ["group", "delete"] and "rg-test-hack" in c["args"] and c["azure_config_dir"]
        for c in final_calls
    )


def test_windows_hermes_script_contract() -> None:
    ps1 = WIN_PS1.read_text(encoding="utf-8")
    for required in (
        "uv tool install",
        "hermes-agent",
        "h100-cluster",
        "HACKATHON_LLM_API_KEY",
        "transport: chat_completions",
        "hermes dashboard",
        "hermes desktop",
        "start-hackathon-tunnel.ps1",
    ):
        assert required in ps1, f"missing {required!r} in setup-windows-hermes.ps1"


def test_standalone_compose_overlay_renders() -> None:
    if not shutil.which("docker"):
        pytest.skip("docker CLI not installed")
    env = {
        **os.environ,
        "POSTGRES_PASSWORD": "test",
        "FLOWABLE_PASSWORD": "test",
        "INGEST_TOKEN": "test",
        "INTERNAL_BPMN_TOKEN": "test",
        "WEB_SITE_ADDRESS": "hackathon.example.com",
    }
    res = subprocess.run(
        [
            "docker",
            "compose",
            "-f",
            str(DASHBOARD_COMPOSE),
            "-f",
            str(STANDALONE_COMPOSE),
            "config",
        ],
        cwd=str(REPO_ROOT),
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, res.stderr
    assert "caddy:2.9-alpine" in res.stdout
    assert "flush_interval -1" in res.stdout
