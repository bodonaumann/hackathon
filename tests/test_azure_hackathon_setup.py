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
OPERATOR_SH = REPO_ROOT / "scripts" / "operator.sh"
WIN_PS1 = REPO_ROOT / "scripts" / "setup-windows-hermes.ps1"
STANDALONE_COMPOSE = REPO_ROOT / "docker" / "docker-compose.standalone.yml"
DASHBOARD_COMPOSE = REPO_ROOT / "docker" / "docker-compose.dashboard.yml"


def _make_mock_az(tmp_path: Path) -> tuple[Path, Path, Path]:
    """Create a stateful fake `az` binary that records every call and captures custom-data."""
    log_path = tmp_path / "az-calls.jsonl"
    vms_state_path = tmp_path / "az-vms.json"
    ci_dir = tmp_path / "captured-cloud-init"
    ci_dir.mkdir()
    mock_az = tmp_path / "mock-az"
    mock_az.write_text(
        f"""#!/usr/bin/env python3
import json, os, shutil, sys
from pathlib import Path

log_path = Path({str(log_path)!r})
vms_state_path = Path({str(vms_state_path)!r})
ci_dir = Path({str(ci_dir)!r})
args = sys.argv[1:]

def load_vms():
    if vms_state_path.is_file():
        return json.loads(vms_state_path.read_text(encoding="utf-8"))
    return {{}}

def save_vms(vms):
    vms_state_path.write_text(json.dumps(vms), encoding="utf-8")

# Capture --custom-data <file> before the temp file is cleaned up.
# NOTE: `az vm create --custom-data` takes a bare file path (NOT `@file`), and on hosts
# using a containerized `az` wrapper (mounting `$HOME` and `$PWD`, not `/tmp`), the temp
# file must live under `$HOME` (or `HACKATHON_TMP_ROOT`) and exist with 0600 permissions.
custom_data_modes = {{}}
for i, tok in enumerate(args):
    if tok == "--custom-data" and i + 1 < len(args) and not args[i + 1].startswith("@"):
        src = Path(args[i + 1])
        vm_name = "unknown"
        if "--name" in args:
            vm_name = args[args.index("--name") + 1]
        if src.is_file():
            # Real Azure CLI encodes custom_data with latin-1 before base64-encoding.
            src.read_text(encoding="utf-8").encode("latin-1")
            custom_data_modes[vm_name] = oct(src.stat().st_mode & 0o777)
            shutil.copyfile(src, ci_dir / f"{{vm_name}}.sh")

rec = {{"args": args, "azure_config_dir": os.environ.get("AZURE_CONFIG_DIR", ""), "custom_data_modes": custom_data_modes}}
with log_path.open("a", encoding="utf-8") as fh:
    fh.write(json.dumps(rec) + "\\n")

if args[:2] == ["account", "show"]:
    print(json.dumps({{"id": "sub-1111", "tenantId": "tenant-2222"}}))
elif args[:3] == ["ad", "sp", "create-for-rbac"]:
    print(json.dumps({{"appId": "sp-client-3333", "password": "sp-secret-4444", "tenant": "tenant-2222"}}))
elif args[:2] == ["vm", "list-usage"]:
    print(json.dumps([{{"name": {{"value": "standardNCadsH100v5Family"}}, "currentValue": 0, "limit": 80}}]))
elif args[:2] == ["vm", "create"]:
    vm_name = args[args.index("--name") + 1]
    size = args[args.index("--size") + 1] if "--size" in args else "Standard_D4s_v5"
    if size == os.environ.get("MOCK_FAIL_SKU", ""):
        sys.stderr.write("ERROR: OverconstrainedAllocationRequest\\n")
        sys.exit(1)
    vms = load_vms()
    if vm_name.startswith("vm-hackathon-h100-"):
        idx = int(vm_name.rsplit("-", 1)[-1])
        loc = args[args.index("--location") + 1] if "--location" in args else "eastus2"
        oct_map = {{"centralus": 43, "eastus2": 44, "eastus": 45}}
        vnet_arg = args[args.index("--vnet-name") + 1] if "--vnet-name" in args else "vnet-hackathon"
        oct_val = oct_map.get(loc, 42) if vnet_arg != "vnet-hackathon" else 42
        vms[vm_name] = {{"name": vm_name, "location": loc, "tags": {{"role": "h100"}}, "hardwareProfile": {{"vmSize": size}}, "powerState": "VM running", "privateIps": f"10.{{oct_val}}.1.{{9 + idx}}", "publicIps": ""}}
    elif vm_name.startswith("vm-hackathon-workspace"):
        idx = int(vm_name.rsplit("-", 1)[-1]) if vm_name != "vm-hackathon-workspace" else 1
        role = "workspace-agent" if idx == 3 else "workspace"
        vms[vm_name] = {{"name": vm_name, "tags": {{"role": role}}, "hardwareProfile": {{"vmSize": size}}, "powerState": "VM running", "privateIps": f"10.42.1.{{20 + idx}}", "publicIps": f"20.10.20.{{30 + idx - 1}}"}}
    elif vm_name.startswith("vm-hackathon-demo-") or vm_name == "vm-hackathon-web":
        idx = int(vm_name.rsplit("-", 1)[-1]) if vm_name.startswith("vm-hackathon-demo-") else 1
        vms[vm_name] = {{"name": vm_name, "tags": {{"role": "demo"}}, "hardwareProfile": {{"vmSize": size}}, "powerState": "VM running", "privateIps": f"10.42.1.{{49 + idx}}", "publicIps": f"20.10.20.{{39 + idx}}"}}
    save_vms(vms)
elif args[:2] == ["vm", "deallocate"]:
    vm_name = args[args.index("--name") + 1]
    vms = load_vms()
    if vm_name in vms:
        vms[vm_name]["powerState"] = "VM deallocated"
        save_vms(vms)
elif args[:2] == ["vm", "start"]:
    vm_name = args[args.index("--name") + 1]
    vms = load_vms()
    if vm_name in vms:
        vms[vm_name]["powerState"] = "VM running"
        save_vms(vms)
elif args[:2] == ["vm", "delete"]:
    vm_name = args[args.index("--name") + 1]
    vms = load_vms()
    vms.pop(vm_name, None)
    save_vms(vms)
elif args[:2] == ["vm", "list"]:
    print(json.dumps(list(load_vms().values())))
elif args[:3] == ["network", "vnet", "show"]:
    vname = args[args.index("--name") + 1] if "--name" in args else "vnet-hackathon"
    vnet_flag = log_path.parent / f"{{vname}}-created.flag"
    if not vnet_flag.is_file():
        sys.stderr.write("ERROR: (ResourceNotFound) VNet not found\\n")
        sys.exit(3)
    print(json.dumps({{"name": vname}}))
elif args[:3] == ["network", "vnet", "create"]:
    vname = args[args.index("--name") + 1] if "--name" in args else "vnet-hackathon"
    vnet_flag = log_path.parent / f"{{vname}}-created.flag"
    if vnet_flag.is_file() and "--subnet-name" in args:
        sys.stderr.write("ERROR: (InUseSubnetCannotBeDeleted) Subnet AzureBastionSubnet is in use\\n")
        sys.exit(1)
    vnet_flag.write_text("1", encoding="utf-8")
elif args[:2] == ["vm", "list-ip-addresses"]:
    vm_name = args[args.index("--name") + 1]
    query = args[args.index("--query") + 1] if "--query" in args else ""
    vms = load_vms()
    vm = vms.get(vm_name)
    if vm is not None:
        print(vm["privateIps"] if "privateIp" in query else vm["publicIps"])
    elif vm_name.startswith("vm-hackathon-h100-"):
        idx = int(vm_name.rsplit("-", 1)[-1])
        print(f"10.42.1.{{9 + idx}}" if "privateIp" in query else "")
    elif vm_name.startswith("vm-hackathon-workspace"):
        idx = int(vm_name.rsplit("-", 1)[-1]) if vm_name != "vm-hackathon-workspace" else 1
        print(f"10.42.1.{{20 + idx}}" if "privateIp" in query else f"20.10.20.{{30 + idx - 1}}")
    elif vm_name.startswith("vm-hackathon-demo-") or vm_name == "vm-hackathon-web":
        idx = int(vm_name.rsplit("-", 1)[-1]) if vm_name.startswith("vm-hackathon-demo-") else 1
        print(f"10.42.1.{{49 + idx}}" if "privateIp" in query else f"20.10.20.{{39 + idx}}")
""",
        encoding="utf-8",
    )
    mock_az.chmod(0o755)
    return mock_az, log_path, ci_dir


def test_shell_syntax_and_shellcheck() -> None:
    for script in (SETUP_SH, OPERATOR_SH):
        res = subprocess.run(
            ["bash", "-n", str(script)], check=False, capture_output=True, text=True
        )
        assert res.returncode == 0, res.stderr

    sc = shutil.which("shellcheck") or str(Path.home() / ".local" / "bin" / "shellcheck")
    if Path(sc).is_file():
        sc_res = subprocess.run(
            [sc, "-x", str(SETUP_SH), str(OPERATOR_SH)],
            cwd=str(REPO_ROOT),
            check=False,
            capture_output=True,
            text=True,
        )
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
    assert "vm-hackathon-workspace-1" in combined
    assert "vm-hackathon-workspace-2" in combined
    assert "vm-hackathon-workspace-3" in combined
    assert "vm-hackathon-demo-1" in combined
    assert "vm-hackathon-demo-2" in combined
    assert "vm-hackathon-demo-3" in combined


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
    assert "WORKSPACE_AGENT_TOKEN=wsa-" in env_text

    # 2. provision (strictly SP API key -> 2 H100s via vlm-gate + 3 Workspaces + 3 Demo VMs + Windows handoff)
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
            "--with-demo",
            "--demo-domains",
            "demo1.example.com,demo2.example.com,demo3.example.com",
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
    assert len(vm_creates) == 8  # 2 H100 + 3 workspaces + 3 demo VMs
    for c in vm_creates:
        assert c["azure_config_dir"], "VM create must run inside isolated SP AZURE_CONFIG_DIR"
        cd_val = c["args"][c["args"].index("--custom-data") + 1]
        assert not cd_val.startswith("@"), f"--custom-data must not use @ prefix: {cd_val}"
        assert not cd_val.startswith("/tmp/"), (
            f"--custom-data must live under $HOME (not /tmp) so containerized az wrappers see it: {cd_val}"
        )
        vm_n = c["args"][c["args"].index("--name") + 1]
        assert c["custom_data_modes"].get(vm_n) == "0o600"
        assert not Path(cd_val).exists(), f"temp custom-data file leaked after exit: {cd_val}"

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
        assert c["args"][c["args"].index("--image") + 1] == "Canonical:ubuntu-24_04-lts:cvm:latest"
        assert "--priority" in c["args"]
        assert "Spot" in c["args"]

    # Verify NSG rules all obey Azure's [100, 4096] priority range and block Internet -> port 8000 on nsg-h100
    nsg_rules = [c["args"] for c in calls if c["args"][:4] == ["network", "nsg", "rule", "create"]]
    for r in nsg_rules:
        prio = int(r[r.index("--priority") + 1])
        assert 100 <= prio <= 4096, f"Azure NSG priority out of [100, 4096]: {prio} in {r}"
    assert any(
        "nsg-h100" in r and "deny-vllm-internet" in r and "Deny" in r and "8000" in r
        for r in nsg_rules
    )

    # Verify captured cloud-init scripts parse cleanly and wire H100 vlm-gate -> 3 Workspaces -> 3 Demo VMs
    expected_vms = (
        "vm-hackathon-h100-1",
        "vm-hackathon-h100-2",
        "vm-hackathon-workspace-1",
        "vm-hackathon-workspace-2",
        "vm-hackathon-workspace-3",
        "vm-hackathon-demo-1",
        "vm-hackathon-demo-2",
        "vm-hackathon-demo-3",
    )
    for vm_name in expected_vms:
        ci_script = ci_dir / f"{vm_name}.sh"
        assert ci_script.is_file(), f"missing captured cloud-init for {vm_name}"
        chk = subprocess.run(
            ["bash", "-n", str(ci_script)], check=False, capture_output=True, text=True
        )
        assert chk.returncode == 0, f"{vm_name} cloud-init syntax error: {chk.stderr}"

    # VLM machine MUST run loopback vLLM behind scripts/vlm_gate.py + node-bridge (:8787)
    h100_ci = (ci_dir / "vm-hackathon-h100-1.sh").read_text(encoding="utf-8")
    assert "127.0.0.1:8000:8000" in h100_ci
    assert "scripts/vlm_gate.py" in h100_ci
    assert "hackathon.server.vlm_gate node-bridge" in h100_ci

    # Every workspace VM (1..3) has GitHub repo + Hermes CLI configured for vlm-gate
    for ws_idx in (1, 2, 3):
        ws_ci = (ci_dir / f"vm-hackathon-workspace-{ws_idx}.sh").read_text(encoding="utf-8")
        assert "/srv/hackathon" in ws_ci
        assert "hermes-agent" in ws_ci
        assert "provider: vlm-gate" in ws_ci
        assert "/api/vlm/v1" in ws_ci
        assert "transport: chat_completions" in ws_ci
    ws1_ci = (ci_dir / "vm-hackathon-workspace-1.sh").read_text(encoding="utf-8")
    assert "server 10.42.1.10:8787" in ws1_ci
    assert "server 10.42.1.11:8787" in ws1_ci
    ws3_ci = (ci_dir / "vm-hackathon-workspace-3.sh").read_text(encoding="utf-8")
    assert "hackathon.server.vlm_gate workspace-agent" in ws3_ci
    assert "8790" in ws3_ci

    for demo_idx, dom in ((1, "demo1.example.com"), (2, "demo2.example.com"), (3, "demo3.example.com")):
        demo_ci = (ci_dir / f"vm-hackathon-demo-{demo_idx}.sh").read_text(encoding="utf-8")
        assert "scripts/build_site.py" in demo_ci
        assert "docker-compose.standalone.yml" in demo_ci
        assert f"WEB_SITE_ADDRESS={dom}" in demo_ci
        assert "VLM_UPSTREAM_URL=http://10.42.1.21:8787" in demo_ci
        assert "WORKSPACE_AGENT_URL=http://10.42.1.23:8790" in demo_ci

    # Verify team handoff files written outside git with tight permissions
    endpoints = json.loads((state_dir / "team-handoff" / "endpoints.json").read_text(encoding="utf-8"))
    assert endpoints["workspace_public_ip"] == "20.10.20.30"
    assert len(endpoints["workspace_vms"]) == 3
    assert len(endpoints["demo_vms"]) == 3
    assert endpoints["demo_urls"] == [
        "https://demo1.example.com",
        "https://demo2.example.com",
        "https://demo3.example.com",
    ]
    assert endpoints["h100_private_ips"] == ["10.42.1.10", "10.42.1.11"]
    assert endpoints["web_public_ip"] == "20.10.20.40"
    assert endpoints["web_url"] == "https://demo1.example.com"
    win_connect = (state_dir / "team-handoff" / "connect-windows.ps1").read_text(encoding="utf-8")
    assert '-WorkspaceHost "20.10.20.30"' in win_connect
    assert '-ModelId "Qwen/Qwen3-32B-FP8"' in win_connect

    # 3. scale-h100 -> 3 nodes + refreshes nginx upstream via az vm run-command invoke on workspace-1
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
    assert "vm-hackathon-workspace-1" in run_cmds[0]
    script_arg = run_cmds[0][run_cmds[0].index("--scripts") + 1]
    b64_chunk = script_arg.split("'")[3]
    decoded_nginx = base64.b64decode(b64_chunk).decode("utf-8")
    assert "server 10.42.1.10:8787" in decoded_nginx
    assert "server 10.42.1.11:8787" in decoded_nginx
    assert "server 10.42.1.12:8787" in decoded_nginx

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
        "vlm-gate",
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


def test_bootstrap_workspace_then_operator_full_lifecycle(tmp_path: Path) -> None:
    state_dir = tmp_path / "azure-state"
    mock_az, log_path, ci_dir = _make_mock_az(tmp_path)
    ssh_log = tmp_path / "ssh-calls.jsonl"
    scp_dir = tmp_path / "scp-captured"
    scp_dir.mkdir()

    mock_ssh = tmp_path / "mock-ssh"
    mock_ssh.write_text(
        f"""#!/usr/bin/env python3
import json, sys
from pathlib import Path
with Path({str(ssh_log)!r}).open("a", encoding="utf-8") as fh:
    fh.write(json.dumps(sys.argv[1:]) + "\\n")
""",
        encoding="utf-8",
    )
    mock_ssh.chmod(0o755)

    mock_scp = tmp_path / "mock-scp"
    mock_scp.write_text(
        f"""#!/usr/bin/env python3
import shutil, sys
from pathlib import Path
dst_dir = Path({str(scp_dir)!r})
args = [a for a in sys.argv[1:] if not a.startswith("-") and ":" not in a]
for a in args:
    p = Path(a)
    if p.is_file():
        name = "azure.env" if "AZURE_CLIENT_ID=" in p.read_text(errors="ignore") else p.name
        shutil.copyfile(p, dst_dir / name)
""",
        encoding="utf-8",
    )
    mock_scp.chmod(0o755)

    mock_curl = tmp_path / "mock-curl"
    mock_curl.write_text('#!/usr/bin/env bash\necho \'{"data":[{"id":"Qwen/Qwen3-32B-FP8"}]}\'\n')
    mock_curl.chmod(0o755)

    nginx_conf = tmp_path / "nginx" / "hackathon-vllm.conf"
    reload_flag = tmp_path / "nginx-reloads.log"
    hermes_home = tmp_path / "hermes-home"

    env = {
        **os.environ,
        "AZ_BIN": str(mock_az),
        "SSH_BIN": str(mock_ssh),
        "SCP_BIN": str(mock_scp),
        "CURL_BIN": str(mock_curl),
        "SSH_WAIT_SLEEP": "0",
        "NGINX_CONF_PATH": str(nginx_conf),
        "NGINX_RELOAD_CMD": f"echo reloaded >> {reload_flag}",
        "HERMES_HOME_DIR": str(hermes_home),
    }

    # Stage 1: init-key
    r_init = subprocess.run(
        [
            "bash",
            str(SETUP_SH),
            "init-key",
            "--state-dir",
            str(state_dir),
            "--rg",
            "rg-op-test",
            "--location",
            "westeurope",
        ],
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )
    assert r_init.returncode == 0, r_init.stdout + r_init.stderr

    # Stage 2: bootstrap-workspace (creates 3 Workspace VMs; secret NEVER in cloud-init; copied via scp to workspace-1)
    r_boot = subprocess.run(
        [
            "bash",
            str(SETUP_SH),
            "bootstrap-workspace",
            "--state-dir",
            str(state_dir),
            "--allowed-cidr",
            "203.0.113.5/32",
        ],
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )
    assert r_boot.returncode == 0, r_boot.stdout + r_boot.stderr

    calls_after_boot = [json.loads(ln) for ln in log_path.read_text(encoding="utf-8").splitlines()]
    boot_vm_creates = [c for c in calls_after_boot if c["args"][:2] == ["vm", "create"]]
    assert [c["args"][c["args"].index("--name") + 1] for c in boot_vm_creates] == [
        "vm-hackathon-workspace-1",
        "vm-hackathon-workspace-2",
        "vm-hackathon-workspace-3",
    ]

    ws_ci = (ci_dir / "vm-hackathon-workspace-1.sh").read_text(encoding="utf-8")
    assert subprocess.run(["bash", "-n", str(ci_dir / "vm-hackathon-workspace-1.sh")], check=False).returncode == 0
    assert "InstallAzureCLIDeb" in ws_ci
    assert "return 503" in ws_ci
    assert "sp-secret-4444" not in ws_ci, "SP secret must NEVER appear in VM cloud-init"
    copied_env = (scp_dir / "azure.env").read_text(encoding="utf-8")
    assert "SSH_KEY_PATH=/home/hackathon/.config/hackathon/azure-cloud/hackathon_ed25519" in copied_env

    # Stage 3a: operator.sh h100-up (from Workspace-1 VM)
    r_h100 = subprocess.run(
        [
            "bash",
            str(OPERATOR_SH),
            "h100-up",
            "--state-dir",
            str(state_dir),
            "--count",
            "2",
            "--model",
            "Qwen/Qwen3-32B-FP8",
            "--no-wait",
        ],
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )
    assert r_h100.returncode == 0, r_h100.stdout + r_h100.stderr
    assert "server 10.42.1.10:8787" in nginx_conf.read_text(encoding="utf-8")
    assert "server 10.42.1.11:8787" in nginx_conf.read_text(encoding="utf-8")
    assert reload_flag.is_file()
    assert "default: Qwen/Qwen3-32B-FP8" in (hermes_home / "config.yaml").read_text(encoding="utf-8")
    assert "provider: vlm-gate" in (hermes_home / "config.yaml").read_text(encoding="utf-8")
    assert stat.S_IMODE((hermes_home / ".env").stat().st_mode) == 0o600

    # Stage 3b: operator.sh status
    r_status = subprocess.run(
        ["bash", str(OPERATOR_SH), "status", "--state-dir", str(state_dir)],
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )
    assert r_status.returncode == 0, r_status.stdout + r_status.stderr
    assert "vm-hackathon-h100-1" in r_status.stdout
    assert "HEALTHY" in r_status.stdout

    # Stage 3c: operator.sh h100-stop -> deallocates GPUs + resets nginx to 503
    r_stop = subprocess.run(
        ["bash", str(OPERATOR_SH), "h100-stop", "--state-dir", str(state_dir)],
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )
    assert r_stop.returncode == 0, r_stop.stdout + r_stop.stderr
    assert "return 503" in nginx_conf.read_text(encoding="utf-8")

    # Stage 3d: operator.sh h100-start -> starts GPUs + restores nginx pool
    r_start = subprocess.run(
        ["bash", str(OPERATOR_SH), "h100-start", "--state-dir", str(state_dir), "--no-wait"],
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )
    assert r_start.returncode == 0, r_start.stdout + r_start.stderr
    assert "server 10.42.1.10:8787" in nginx_conf.read_text(encoding="utf-8")
    assert "server 10.42.1.11:8787" in nginx_conf.read_text(encoding="utf-8")

    # Stage 3e: operator.sh demo-up (3 demo VMs) + demo-deploy (over private VNet SSH) + team-bundle
    r_web = subprocess.run(
        [
            "bash",
            str(OPERATOR_SH),
            "demo-up",
            "--state-dir",
            str(state_dir),
            "--domains",
            "d1.example.com,d2.example.com,d3.example.com",
        ],
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )
    assert r_web.returncode == 0, r_web.stdout + r_web.stderr
    endpoints = json.loads((state_dir / "team-handoff" / "endpoints.json").read_text(encoding="utf-8"))
    assert endpoints["demo_urls"] == [
        "https://d1.example.com",
        "https://d2.example.com",
        "https://d3.example.com",
    ]
    assert endpoints["web_url"] == "https://d1.example.com"

    r_dep = subprocess.run(
        ["bash", str(OPERATOR_SH), "demo-deploy", "--state-dir", str(state_dir)],
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )
    assert r_dep.returncode == 0, r_dep.stdout + r_dep.stderr
    ssh_calls = [json.loads(ln) for ln in ssh_log.read_text(encoding="utf-8").splitlines()]
    for priv_ip in ("10.42.1.50", "10.42.1.51", "10.42.1.52"):
        assert any(
            f"hackathon@{priv_ip}" in call and any("build_site.py" in a for a in call)
            for call in ssh_calls
        )

    r_bundle = subprocess.run(
        ["bash", str(OPERATOR_SH), "team-bundle", "--state-dir", str(state_dir)],
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )
    assert r_bundle.returncode == 0, r_bundle.stdout + r_bundle.stderr
    assert "scp -r" in r_bundle.stderr

    # Stage 3f: teardown --keep-workspace deletes H100s + all 3 Demo VMs only (keeps 3 Workspace VMs)
    r_keep = subprocess.run(
        ["bash", str(OPERATOR_SH), "teardown", "--state-dir", str(state_dir), "--keep-workspace"],
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )
    assert r_keep.returncode == 0, r_keep.stdout + r_keep.stderr
    calls_keep = [json.loads(ln) for ln in log_path.read_text(encoding="utf-8").splitlines()]
    vm_deletes = [c["args"][c["args"].index("--name") + 1] for c in calls_keep if c["args"][:2] == ["vm", "delete"]]
    assert set(vm_deletes) == {
        "vm-hackathon-h100-1",
        "vm-hackathon-h100-2",
        "vm-hackathon-demo-1",
        "vm-hackathon-demo-2",
        "vm-hackathon-demo-3",
    }
    assert not any(c["args"][:2] == ["group", "delete"] for c in calls_keep)

    # Stage 3g: full teardown deletes RG
    r_all = subprocess.run(
        ["bash", str(OPERATOR_SH), "teardown", "--state-dir", str(state_dir)],
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )
    assert r_all.returncode == 0, r_all.stdout + r_all.stderr
    calls_final = [json.loads(ln) for ln in log_path.read_text(encoding="utf-8").splitlines()]
    assert any(c["args"][:2] == ["group", "delete"] and "rg-op-test" in c["args"] for c in calls_final)

    # Every NSG rule priority must stay within Azure ARM's [100, 4096] range, and operator.sh
    # commands (h100-up / web-up) must never clobber allow-ssh's caller CIDR with VirtualNetwork.
    op_nsg_rules = [
        c["args"] for c in calls_final if c["args"][:4] == ["network", "nsg", "rule", "create"]
    ]
    for r in op_nsg_rules:
        prio = int(r[r.index("--priority") + 1])
        assert 100 <= prio <= 4096, f"Azure NSG priority out of [100, 4096]: {prio} in {r}"
        if r[r.index("--name") + 1] == "allow-ssh":
            src_prefix = r[r.index("--source-address-prefixes") + 1]
            assert src_prefix == "203.0.113.5/32", f"allow-ssh clobbered with {src_prefix}"


def test_foundry_vlm_gate_managed_identity_workspace_and_operator_flow(tmp_path: Path) -> None:
    """Pin Managed-Identity + Azure AI Foundry (`ucc-team2-foundry`) wiring into Workspace-1 VLM Gate and operator.sh."""
    state_dir = tmp_path / "foundry-state"
    state_dir.mkdir(mode=0o700)
    ssh_key = state_dir / "hackathon_ed25519"
    ssh_key.write_text("PRIVATE\n", encoding="utf-8")
    ssh_key.chmod(0o600)
    (state_dir / "hackathon_ed25519.pub").write_text("ssh-ed25519 AAAAC3Nza test\n", encoding="utf-8")

    foundry_secret = "foundry-secret-key-ucc-team2-xyz"
    vlm_cluster_secret = "vlm-cluster-gw-secret-key-789"
    env_file = state_dir / "azure.env"
    env_file.write_text(
        "AZURE_TENANT_ID=b1666179-c59c-4cb0-9368-0d5a0edc5484\n"
        "AZURE_SUBSCRIPTION_ID=6fa1296d-2ad1-4fda-9d6e-15ca24da249d\n"
        "AZURE_RESOURCE_GROUP=rg-ucc-customer-segments-team2\n"
        "AZURE_LOCATION=switzerlandnorth\n"
        "AZURE_AUTH_MODE=managed-identity\n"
        "AZURE_MANAGED_IDENTITY_ID=/subscriptions/6fa1296d-2ad1-4fda-9d6e-15ca24da249d/resourcegroups/rg-ucc-customer-segments-team2/providers/Microsoft.ManagedIdentity/userAssignedIdentities/id-hackathon-team2-ops\n"
        "AZURE_MANAGED_IDENTITY_CLIENT_ID=d30993a2-410d-4ecf-8dbb-b343a022547c\n"
        "AZURE_FOUNDRY_NAME=ucc-team2-foundry\n"
        "AZURE_FOUNDRY_ENDPOINT=https://ucc-team2-foundry.cognitiveservices.azure.com/\n"
        f"AZURE_FOUNDRY_API_KEY={foundry_secret}\n"
        "AZURE_FOUNDRY_MODEL=gpt-4.1\n"
        "AZURE_FOUNDRY_MODELS=gpt-4.1,gpt-5-mini\n"
        "HACKATHON_LLM_API_KEY=hk-ucc-team2-secret-123456\n"
        "WORKSPACE_AGENT_TOKEN=wsa-ucc-team2-secret-654321\n"
        f"SSH_KEY_PATH={ssh_key}\n",
        encoding="utf-8",
    )
    env_file.chmod(0o600)

    mock_az, log_path, ci_dir = _make_mock_az(tmp_path)
    mock_ssh = tmp_path / "mock-ssh"
    mock_ssh.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
    mock_ssh.chmod(0o755)
    mock_scp = tmp_path / "mock-scp"
    mock_scp.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
    mock_scp.chmod(0o755)
    mock_curl = tmp_path / "mock-curl"
    mock_curl.write_text('#!/usr/bin/env bash\necho \'{"data":[{"id":"gpt-4.1"},{"id":"gpt-5-mini"}]}\'\n', encoding="utf-8")
    mock_curl.chmod(0o755)

    nginx_conf = tmp_path / "nginx" / "hackathon-vllm.conf"
    reload_flag = tmp_path / "nginx-reloads.log"
    hermes_home = tmp_path / "hermes-home"
    systemd_dir = tmp_path / "systemd"
    etc_hack_dir = tmp_path / "etc-hackathon"

    env = {
        **os.environ,
        "AZ_BIN": str(mock_az),
        "SSH_BIN": str(mock_ssh),
        "SCP_BIN": str(mock_scp),
        "CURL_BIN": str(mock_curl),
        "SSH_WAIT_SLEEP": "0",
        "NGINX_CONF_PATH": str(nginx_conf),
        "NGINX_RELOAD_CMD": f"echo reloaded >> {reload_flag}",
        "HERMES_HOME_DIR": str(hermes_home),
        "VLM_SYSTEMD_DIR": str(systemd_dir),
        "VLM_ETC_DIR": str(etc_hack_dir),
        "SYSTEMCTL_CMD": "true",
    }

    # 1. bootstrap-workspace works in AZURE_AUTH_MODE=managed-identity without AZURE_CLIENT_SECRET
    # and wires Workspace-1 local VLM Gate + Foundry node-bridge (:11435 -> :8788 -> :8787 nginx) + Hermes gpt-4.1
    r_boot = subprocess.run(
        [
            "bash",
            str(SETUP_SH),
            "bootstrap-workspace",
            "--state-dir",
            str(state_dir),
            "--allowed-cidr",
            "203.0.113.5/32",
        ],
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )
    assert r_boot.returncode == 0, r_boot.stdout + r_boot.stderr

    ws1_ci = (ci_dir / "vm-hackathon-workspace-1.sh").read_text(encoding="utf-8")
    assert subprocess.run(["bash", "-n", str(ci_dir / "vm-hackathon-workspace-1.sh")], check=False).returncode == 0
    assert "hackathon-vlm-gate.service" in ws1_ci
    assert "hackathon-vlm-bridge.service" in ws1_ci
    assert "ucc-team2-foundry" in ws1_ci
    assert "server 127.0.0.1:8788" in ws1_ci
    assert "location /_foundry/" in ws1_ci
    assert "default: gpt-4.1" in ws1_ci

    ws3_ci = (ci_dir / "vm-hackathon-workspace-3.sh").read_text(encoding="utf-8")
    assert "--model gpt-4.1" in ws3_ci

    # Verify Workspace-1 VM create attached the User-Assigned Managed Identity id-hackathon-team2-ops
    calls = [json.loads(ln) for ln in log_path.read_text(encoding="utf-8").splitlines()]
    assert any(c["args"][:4] == ["network", "nat", "gateway", "create"] for c in calls), (
        "ensure_network must attach an Azure NAT Gateway so private GPU VMs (--public-ip-address '') have outbound SNAT"
    )
    ws1_create = next(
        c["args"] for c in calls if c["args"][:2] == ["vm", "create"] and "vm-hackathon-workspace-1" in c["args"]
    )
    assert "--assign-identity" in ws1_create
    assert any("id-hackathon-team2-ops" in a for a in ws1_create)

    # 2. operator.sh foundry-up installs/updates local VLM Gate + Foundry bridge units, reloads nginx :8787 -> 127.0.0.1:8788,
    # updates Hermes config to gpt-4.1, and keeps vlm-gate.env at mode 0600
    r_fup = subprocess.run(
        [
            "bash",
            str(OPERATOR_SH),
            "foundry-up",
            "--state-dir",
            str(state_dir),
            "--no-wait",
        ],
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )
    assert r_fup.returncode == 0, r_fup.stdout + r_fup.stderr
    assert (systemd_dir / "hackathon-vlm-gate.service").is_file()
    assert (systemd_dir / "hackathon-vlm-bridge.service").is_file()
    gate_env = etc_hack_dir / "vlm-gate.env"
    assert gate_env.is_file()
    assert stat.S_IMODE(gate_env.stat().st_mode) == 0o600
    gate_env_txt = gate_env.read_text(encoding="utf-8")
    assert "AZURE_FOUNDRY_ENDPOINT=https://ucc-team2-foundry.cognitiveservices.azure.com/" in gate_env_txt
    assert "AZURE_FOUNDRY_MODELS=gpt-4.1,gpt-5-mini" in gate_env_txt
    assert "server 127.0.0.1:8788" in nginx_conf.read_text(encoding="utf-8")
    assert "location /_foundry/" in nginx_conf.read_text(encoding="utf-8")
    assert "location /_vlm_cluster/" in nginx_conf.read_text(encoding="utf-8")
    assert "default: gpt-4.1" in (hermes_home / "config.yaml").read_text(encoding="utf-8")
    assert "context_length: 128000" in (hermes_home / "config.yaml").read_text(encoding="utf-8")

    # 3. operator.sh h100-up with V100 SKU (`Standard_NC12s_v3`) alongside Azure AI Foundry:
    #    - uses proprietary non-open NVIDIA driver + `--tensor-parallel-size 2 --dtype float16` + VLM HF model (not `gpt-4.1`)
    #    - auto-wires BOTH Azure VLM cluster VMs into `VLM_CLUSTER_URL=http://10.42.1.10:8787,http://10.42.1.11:8787`
    #    - keeps Workspace-1 nginx pointed solely at unified hybrid bridge `127.0.0.1:8788` (no blind round-robin to raw vLLM)
    r_v100 = subprocess.run(
        [
            "bash",
            str(OPERATOR_SH),
            "h100-up",
            "--state-dir",
            str(state_dir),
            "--count",
            "2",
            "--sku",
            "Standard_NC12s_v3",
            "--no-wait",
        ],
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )
    assert r_v100.returncode == 0, r_v100.stdout + r_v100.stderr
    v100_ci = (ci_dir / "vm-hackathon-h100-1.sh").read_text(encoding="utf-8")
    assert subprocess.run(["bash", "-n", str(ci_dir / "vm-hackathon-h100-1.sh")], check=False).returncode == 0
    assert "-server-open-" not in v100_ci, "Volta V100 must NOT use -server-open- kernel modules"
    assert "${ADMIN_USER}" not in v100_ci, "Cloud-init must not leave unexpanded ${ADMIN_USER} under set -u"
    assert "systemctl restart docker" in v100_ci, "Must restart docker after nvidia-ctk runtime configure"
    assert "-p 127.0.0.1:8000:8000" in v100_ci
    assert "--host 0.0.0.0 --port 8000" in v100_ci, "vLLM inside Docker bridge must listen on 0.0.0.0 while -p restricts to 127.0.0.1"
    assert "--enable-auto-tool-choice" in v100_ci and "--tool-call-parser hermes" in v100_ci
    assert '--nvidia-smi ""' in v100_ci, "vlm_gate.py on GPU VM must pass --nvidia-smi '' so vLLM VRAM is not treated as Ollama VRAM"
    assert "--failed-switch-backoff 5" in v100_ci, "GPU VM vlm_gate.py must not lock out vLLM for 30m during cold model download"
    assert "--tensor-parallel-size 2" in v100_ci
    assert "--dtype float16" in v100_ci
    assert "--model 'gpt-4.1'" not in v100_ci and "'gpt-4.1'" not in v100_ci, "GPU vLLM must not receive Foundry model gpt-4.1"
    assert "--model 'Qwen/" not in v100_ci and "'Qwen/Qwen2.5-VL-7B-Instruct-AWQ'   --host 0.0.0.0 --port 8000" in v100_ci
    assert "--gpu-label 2x-V100-32GB" in v100_ci

    gate_env_hybrid = gate_env.read_text(encoding="utf-8")
    assert "AZURE_FOUNDRY_ENDPOINT=https://ucc-team2-foundry.cognitiveservices.azure.com/" in gate_env_hybrid
    assert "VLM_CLUSTER_URL=http://10.42.1.10:8787,http://10.42.1.11:8787" in gate_env_hybrid
    nginx_hybrid = nginx_conf.read_text(encoding="utf-8")
    assert "server 127.0.0.1:8788" in nginx_hybrid
    assert "server 10.42.1.10:8787" not in nginx_hybrid, "Hybrid nginx must route via 127.0.0.1:8788 unified bridge"

    # 4. operator.sh status shows Azure AI Foundry + Azure VLM GPU cluster nodes cleanly with zero leaked keys
    r_st = subprocess.run(
        ["bash", str(OPERATOR_SH), "status", "--state-dir", str(state_dir)],
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )
    assert r_st.returncode == 0, r_st.stdout + r_st.stderr
    assert "ucc-team2-foundry" in r_st.stdout
    assert "vm-hackathon-h100-1" in r_st.stdout
    assert "vm-hackathon-h100-2" in r_st.stdout
    assert foundry_secret not in (r_st.stdout + r_st.stderr)
    assert vlm_cluster_secret not in (r_st.stdout + r_st.stderr)

    # 5. operator.sh h100-stop deallocates Azure VLM cluster VMs while keeping Foundry bridge online (not 503!)
    r_stop = subprocess.run(
        ["bash", str(OPERATOR_SH), "h100-stop", "--state-dir", str(state_dir)],
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )
    assert r_stop.returncode == 0, r_stop.stdout + r_stop.stderr
    assert "VLM_CLUSTER_URL=\n" in gate_env.read_text(encoding="utf-8")
    assert "server 127.0.0.1:8788" in nginx_conf.read_text(encoding="utf-8")
    # 6. Allocation failure in create_h100_vm propagates non-zero exit code (not swallowed by command substitution)
    r_fail = subprocess.run(
        [
            "bash",
            str(OPERATOR_SH),
            "h100-up",
            "--state-dir",
            str(state_dir),
            "--count",
            "1",
            "--sku",
            "Standard_NC40ads_H100_v5",
            "--spot",
            "--no-wait",
        ],
        env={**env, "MOCK_FAIL_SKU": "Standard_NC40ads_H100_v5"},
        check=False,
        capture_output=True,
        text=True,
    )
    assert r_fail.returncode != 0, "h100-up must exit non-zero when az vm create fails allocation"

    # 7. Multi-region H100 provisioning (`--location centralus`) creates regional VNet `10.43.0.0/16`, NAT Gateway,
    #    two-way Global VNet Peering to `vnet-hackathon` (`switzerlandnorth`), and merges multi-region IPs into `VLM_CLUSTER_URL`
    r_start_sw = subprocess.run(
        ["bash", str(OPERATOR_SH), "h100-start", "--state-dir", str(state_dir), "--no-wait"],
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )
    assert r_start_sw.returncode == 0, r_start_sw.stdout + r_start_sw.stderr

    r_cus = subprocess.run(
        [
            "bash",
            str(OPERATOR_SH),
            "h100-up",
            "--state-dir",
            str(state_dir),
            "--location",
            "centralus",
            "--count",
            "2",
            "--sku",
            "Standard_NC40ads_H100_v5",
            "--model",
            "Qwen/Qwen3-32B-FP8",
            "--max-model-len",
            "65536",
            "--spot",
            "--no-wait",
        ],
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )
    assert r_cus.returncode == 0, r_cus.stdout + r_cus.stderr
    h100_cus_ci = (ci_dir / "vm-hackathon-h100-centralus-1.sh").read_text(encoding="utf-8")
    assert subprocess.run(["bash", "-n", str(ci_dir / "vm-hackathon-h100-centralus-1.sh")], check=False).returncode == 0
    assert "'Qwen/Qwen3-32B-FP8'   --host 0.0.0.0 --port 8000" in h100_cus_ci, (
        "1x H100 SKU (empty extra_flags) must not collapse tab-IFS and drop positional model ID"
    )
    assert "--max-model-len '40960'" in h100_cus_ci, (
        "Qwen3 models have native max_position_embeddings=40960 and must clamp oversized --max-model-len"
    )
    assert "--gpu-label H100-94GB --model Qwen/Qwen3-32B-FP8" in h100_cus_ci, (
        "1x H100 SKU must pass non-empty --model Qwen/Qwen3-32B-FP8 to hackathon-vlm-bridge.service"
    )
    all_calls = [json.loads(ln) for ln in log_path.read_text(encoding="utf-8").splitlines()]
    peer_calls = [c["args"] for c in all_calls if c["args"][:4] == ["network", "vnet", "peering", "create"]]
    assert len(peer_calls) >= 2, f"Expected two-way global VNet peering calls, got {peer_calls}"
    assert any("vnet-hackathon-centralus" in p for p in peer_calls)
    gate_env_multi = gate_env.read_text(encoding="utf-8")
    assert (
        "VLM_CLUSTER_URL=http://10.42.1.10:8787,http://10.42.1.11:8787,http://10.43.1.10:8787,http://10.43.1.11:8787"
        in gate_env_multi
    )




