#!/usr/bin/env bash
# operator.sh - Workspace-1 operator CLI for managing the hackathon Azure fleet:
#   - 3 Workspace VMs (vm-hackathon-workspace-1..3, each with repo + Hermes CLI -> vlm-gate; #3 runs workspace-agent)
#   - VLM GPU VM(s) (vm-hackathon-h100-1.., running loopback vLLM behind scripts/vlm_gate.py + node-bridge :8787)
#   - 3 Demo VMs (vm-hackathon-demo-1..3, serving the dashboard wired to vlm-gate + Workspace-3 Hermes agent)
set -euo pipefail

OP_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=scripts/azure-hackathon-setup.sh
source "$OP_SCRIPT_DIR/azure-hackathon-setup.sh"

NGINX_CONF_PATH="${NGINX_CONF_PATH:-/etc/nginx/conf.d/hackathon-vllm.conf}"
NGINX_RELOAD_CMD="${NGINX_RELOAD_CMD:-sudo /usr/sbin/nginx -t && sudo /usr/bin/systemctl reload nginx}"
HERMES_HOME_DIR="${HERMES_HOME_DIR:-$HOME/.hermes}"
VLM_ETC_DIR="${VLM_ETC_DIR:-/etc/hackathon}"
VLM_SYSTEMD_DIR="${VLM_SYSTEMD_DIR:-/etc/systemd/system}"
SYSTEMCTL_CMD="${SYSTEMCTL_CMD:-sudo systemctl}"
NO_WAIT="false"
KEEP_WORKSPACE="false"
LOCAL_ONLY="false"

op_usage() {
  cat <<'EOF'
Usage: scripts/operator.sh <command> [options]

Run from inside vm-hackathon-workspace-1 (created via azure-hackathon-setup.sh bootstrap-workspace).

Commands:
  status        Show live Azure VM states (3 workspaces, VLM GPU nodes, 3 demo machines), vlm-gate health,
                Azure AI Foundry upstream, nginx pool, Hermes CLI, and Demo VM health. Pass --local on hp04 for local verification.
  foundry-up    Install/update Workspace-1 local vlm-gate + Azure AI Foundry bridge (:11435 -> :8788 -> nginx :8787),
                update Hermes config, and refresh the Windows team handoff bundle.
  h100-up       Provision/scale VLM H100 GPU VM(s) behind vlm-gate, wait for readiness, reload Workspace-1 nginx pool,
                update Hermes config, and refresh the Windows team handoff bundle.
  h100-stop     Deallocate all VLM H100 GPU VMs to stop GPU billing (keeps disks & cached HuggingFace model weights).
  h100-start    Start all deallocated VLM H100 GPU VMs and reload Workspace-1 nginx pool.
  demo-up       Provision the 3 Demo VMs (vm-hackathon-demo-1..3) wired to vlm-gate & Workspace-3 Hermes agent
                (alias: web-up).
  demo-deploy   SSH over private VNet to all Demo VMs, git pull, rebuild static site, restart Docker stack
                (alias: web-deploy).
  team-bundle   Regenerate ~/.config/hackathon/azure-cloud/team-handoff/ (endpoints.json + connect-windows.ps1).
  teardown      Destroy Azure resources (--keep-workspace deletes H100s + Demo VMs only, keeping the 3 Workspaces).

Options:
  --state-dir PATH       Secret/state dir (default: ~/.config/hackathon/azure-cloud)
  --count N              Number of VMs (H100 count for h100-up; Demo VM count for demo-up, default 3)
  --sku SKU              VM SKU override (H100 for h100-up; Demo VM for demo-up)
  --model ID             HuggingFace model ID for vLLM + vlm-gate + Hermes (default: Qwen/Qwen3-32B-FP8)
  --spot                 Use Azure Spot priority for H100 VMs
  --max-model-len N      vLLM --max-model-len (default: 32768)
  --hf-token TOKEN       Optional HuggingFace token for gated models
  --domains CSV          Comma-separated public DNS domains for Demo VMs 1..N (aliases: --domain, --demo-domains)
  --model-domain HOST    Optional public DNS domain for Workspace-1 HTTPS vlm-gate gateway
  --no-wait              Skip waiting for H100 vlm-gate /api/vlm/v1/models readiness after VM creation
  --keep-workspace       (teardown) Keep vm-hackathon-workspace-1..3; delete only H100 & Demo VMs
  --local                (status) Check local workspace, Hermes CLI, and live web URL without Azure login
  --dry-run              Print planned actions without mutating Azure or local nginx
  -h, --help             Show this help
EOF
}

op_log() { printf '[operator] %s\n' "$*" >&2; }

op_load_sp() {
  if [ "$DRY_RUN" = "true" ]; then
    AZURE_TENANT_ID="${AZURE_TENANT_ID:-dry-tenant}"
    AZURE_SUBSCRIPTION_ID="${AZURE_SUBSCRIPTION_ID:-dry-sub}"
    AZURE_CLIENT_ID="${AZURE_CLIENT_ID:-dry-client}"
    AZURE_CLIENT_SECRET="${AZURE_CLIENT_SECRET:-dry-secret}"
    HACKATHON_LLM_API_KEY="${HACKATHON_LLM_API_KEY:-hk-dryrun}"
    WORKSPACE_AGENT_TOKEN="${WORKSPACE_AGENT_TOKEN:-wsa-dryrun}"
    SSH_KEY_PATH="${SSH_KEY_PATH:-$STATE_DIR/hackathon_ed25519}"
  else
    load_env_file
  fi
  sp_login
}

list_role_vms_json() {
  local az
  az="$(resolve_az)"
  "$az" vm list -d --resource-group "$AZURE_RESOURCE_GROUP" -o json
}

discover_h100_names_and_ips() {
  if [ "$DRY_RUN" = "true" ]; then
    local i
    for ((i = 1; i <= H100_COUNT; i++)); do
      printf 'vm-hackathon-h100-%d\t10.42.1.%d\tVM running\n' "$i" "$((9 + i))"
    done
    return 0
  fi
  local vms_json
  vms_json="$(list_role_vms_json)"
  python3 - "$vms_json" <<'PY'
import json, sys
vms = json.loads(sys.argv[1] or "[]")
for vm in sorted(vms, key=lambda x: x.get("name", "")):
    name = vm.get("name", "")
    tags = vm.get("tags") or {}
    if tags.get("role") == "h100" or name.startswith("vm-hackathon-h100-"):
        priv = (vm.get("privateIps") or "").split(",")[0].strip()
        state = vm.get("powerState") or "unknown"
        print(f"{name}\t{priv}\t{state}")
PY
}

discover_workspace_rows() {
  # Prints "name\trole\tpub\tpriv"
  if [ "$DRY_RUN" = "true" ]; then
    local i role
    for ((i = 1; i <= WORKSPACE_COUNT; i++)); do
      role="workspace"
      [ "$i" -eq 3 ] && role="workspace-agent"
      printf 'vm-hackathon-workspace-%d\t%s\t20.0.0.%d\t10.42.1.%d\n' "$i" "$role" "$((9 + i))" "$((20 + i))"
    done
    return 0
  fi
  local vms_json
  vms_json="$(list_role_vms_json)"
  python3 - "$vms_json" <<'PY'
import json, sys
vms = json.loads(sys.argv[1] or "[]")
for vm in sorted(vms, key=lambda x: x.get("name", "")):
    name = vm.get("name", "")
    tags = vm.get("tags") or {}
    role = tags.get("role") or ""
    if role in ("workspace", "workspace-agent") or name.startswith("vm-hackathon-workspace"):
        if not role:
            role = "workspace-agent" if name.endswith("-3") else "workspace"
        priv = (vm.get("privateIps") or "").split(",")[0].strip()
        pub = (vm.get("publicIps") or "").split(",")[0].strip()
        print(f"{name}\t{role}\t{pub}\t{priv}")
PY
}

discover_demo_rows() {
  # Prints "name\tpub\tpriv\turl"
  if [ "$DRY_RUN" = "true" ]; then
    local i dom url pub
    for ((i = 1; i <= DEMO_COUNT; i++)); do
      dom="$(demo_domain_for_index "$i")"
      pub="20.0.0.$((19 + i))"
      url="http://${pub}"
      [ -n "$dom" ] && url="https://${dom}"
      printf 'vm-hackathon-demo-%d\t%s\t10.42.1.%d\t%s\n' "$i" "$pub" "$((49 + i))" "$url"
    done
    return 0
  fi
  local vms_json
  vms_json="$(list_role_vms_json)"
  python3 - "$vms_json" "$DEMO_DOMAINS" <<'PY'
import json, sys
vms = json.loads(sys.argv[1] or "[]")
doms = [d.strip() for d in sys.argv[2].split(",") if d.strip()]
demo_vms = [
    vm for vm in sorted(vms, key=lambda x: x.get("name", ""))
    if (vm.get("tags") or {}).get("role") in ("demo", "web")
    or vm.get("name", "").startswith("vm-hackathon-demo-")
    or vm.get("name") == "vm-hackathon-web"
]
for idx, vm in enumerate(demo_vms):
    name = vm.get("name", "")
    priv = (vm.get("privateIps") or "").split(",")[0].strip()
    pub = (vm.get("publicIps") or "").split(",")[0].strip()
    dom = doms[idx] if idx < len(doms) else ""
    url = f"https://{dom}" if dom else (f"http://{pub}" if pub else "")
    print(f"{name}\t{pub}\t{priv}\t{url}")
PY
}

reload_local_nginx_pool() {
  local ips=("$@")
  local conf
  conf="$(render_nginx_upstream ${ips[@]+"${ips[@]}"})"
  if [ "$DRY_RUN" = "true" ]; then
    op_log "[dry-run] Would write $NGINX_CONF_PATH for VLM Gate pool (${ips[*]:-empty}) and run: $NGINX_RELOAD_CMD"
    return 0
  fi
  local tmp_conf
  tmp_conf="$(make_tmp_file)"
  printf '%s\n' "$conf" >"$tmp_conf"
  _write_root_or_local_file "$NGINX_CONF_PATH" 644 "$tmp_conf"
  bash -c "$NGINX_RELOAD_CMD"
  op_log "Reloaded local nginx VLM Gate pool ($NGINX_CONF_PATH) -> ${ips[*]:-${AZURE_FOUNDRY_NAME:-none}}"
}

sync_local_hermes_config() {
  if [ "$DRY_RUN" = "true" ]; then
    op_log "[dry-run] Would update $HERMES_HOME_DIR/config.yaml (provider=vlm-gate, model=$MODEL_ID) and .env"
    return 0
  fi
  mkdir -p "$HERMES_HOME_DIR"
  chmod 700 "$HERMES_HOME_DIR"
  render_hermes_config "http://127.0.0.1:${VLM_GATE_PORT}/api/vlm/v1" "$MODEL_ID" "HACKATHON_LLM_API_KEY" >"$HERMES_HOME_DIR/config.yaml"
  printf 'HACKATHON_LLM_API_KEY=%s\n' "$HACKATHON_LLM_API_KEY" >"$HERMES_HOME_DIR/.env"
  chmod 600 "$HERMES_HOME_DIR/config.yaml" "$HERMES_HOME_DIR/.env"
  op_log "Updated Hermes CLI config ($HERMES_HOME_DIR/config.yaml) for VLM Gate model $MODEL_ID."
}

wait_for_vlm_gate_ready() {
  local ips=("$@")
  if [ "$DRY_RUN" = "true" ] || [ "$NO_WAIT" = "true" ] || [ "${#ips[@]}" -eq 0 ]; then
    return 0
  fi
  local curl_bin="${CURL_BIN:-curl}"
  local max_tries="${VLLM_WAIT_TRIES:-120}"
  local sleep_sec="${VLLM_WAIT_SLEEP:-5}"
  op_log "Waiting for VLM Gate /api/vlm/v1/models on private VNet (${ips[*]})..."
  local attempt ip
  for attempt in $(seq 1 "$max_tries"); do
    for ip in "${ips[@]}"; do
      if "$curl_bin" -fsS --max-time 4 -H "Authorization: Bearer ${HACKATHON_LLM_API_KEY}" \
        "http://${ip}:${VLM_GATE_PORT}/api/vlm/v1/models" >/dev/null 2>&1; then
        op_log "VLM Gate ready at http://${ip}:${VLM_GATE_PORT}/api/vlm/v1 (attempt ${attempt}/${max_tries})."
        return 0
      fi
    done
    sleep "$sleep_sec"
  done
  warn "Timed out waiting for VLM Gate /api/vlm/v1/models - check: ssh ${ADMIN_USER}@${ips[0]} 'sudo docker logs --tail 30 hackathon-vllm'"
}

refresh_bundle() {
  local h100_ips=("$@")
  local ws_tsv demo_tsv
  ws_tsv="$(discover_workspace_rows)"
  demo_tsv="$(discover_demo_rows)"
  write_team_handoff_fleet "$ws_tsv" "$demo_tsv" ${h100_ips[@]+"${h100_ips[@]}"}
}

op_cmd_status() {
  if [ "$LOCAL_ONLY" = "true" ]; then
    cmd_verify_local
    return 0
  fi
  op_load_sp
  local curl_bin="${CURL_BIN:-curl}"
  if [ "$DRY_RUN" = "true" ]; then
    op_log "[dry-run] Would query Azure VMs in $AZURE_RESOURCE_GROUP and probe VLM Gate nodes, local nginx, Hermes CLI, and 3 Demo VMs."
    return 0
  fi

  local vms_json
  vms_json="$(list_role_vms_json)"
  printf '=== Azure Resource Group: %s (%s) ===\n' "$AZURE_RESOURCE_GROUP" "$AZURE_LOCATION"
  python3 - "$vms_json" <<'PY'
import json, sys
vms = json.loads(sys.argv[1] or "[]")
if not vms:
    print("  (no VMs found)")
for vm in sorted(vms, key=lambda x: x.get("name", "")):
    name = vm.get("name", "")
    role = (vm.get("tags") or {}).get("role", "-")
    size = (vm.get("hardwareProfile") or {}).get("vmSize", "-")
    state = vm.get("powerState", "-")
    loc = vm.get("location", "-")
    priv = vm.get("privateIps") or "-"
    pub = vm.get("publicIps") or "-"
    print(f"  {name:34s} loc={loc:17s} role={role:16s} size={size:26s} state={state:15s} priv={priv:14s} pub={pub}")
PY

  printf '\n=== VLM Gate Endpoints (private VNet) ===\n'
  if [ -n "${AZURE_FOUNDRY_ENDPOINT:-}" ]; then
    local f_name="${AZURE_FOUNDRY_NAME:-azure-ai-foundry}"
    local f_models="${AZURE_FOUNDRY_MODELS:-$MODEL_ID}"
    if "$curl_bin" -fsS --max-time 3 -H "Authorization: Bearer ${HACKATHON_LLM_API_KEY}" \
      "http://127.0.0.1:${VLM_GATE_PORT}/api/vlm/v1/models" >/dev/null 2>&1; then
      printf '  %-26s %s (models: %s)  HEALTHY\n' "$f_name" "$AZURE_FOUNDRY_ENDPOINT" "$f_models"
    else
      printf '  %-26s %s (models: %s)  NOT READY\n' "$f_name" "$AZURE_FOUNDRY_ENDPOINT" "$f_models"
    fi
  fi
  if [ -n "${VLM_CLUSTER_URL:-}" ]; then
    printf '  %-26s %s  LINKED\n' "vlm-machines-cluster" "$VLM_CLUSTER_URL"
  fi
  local name ip state
  while IFS=$'\t' read -r name ip state; do
    [ -n "$name" ] || continue
    if [ -n "$ip" ] && "$curl_bin" -fsS --max-time 3 -H "Authorization: Bearer ${HACKATHON_LLM_API_KEY}" \
      "http://${ip}:${VLM_GATE_PORT}/api/vlm/v1/models" >/dev/null 2>&1; then
      printf '  %-26s http://%s:%d/api/vlm/v1  HEALTHY\n' "$name" "$ip" "$VLM_GATE_PORT"
    else
      printf '  %-26s http://%s:%d/api/vlm/v1  NOT READY (%s)\n' "$name" "${ip:-none}" "$VLM_GATE_PORT" "$state"
    fi
  done < <(discover_h100_names_and_ips)

  printf '\n=== Local Workspace-1 VLM Gate Proxy & Hermes CLI ===\n'
  if "$curl_bin" -fsS --max-time 3 -H "Authorization: Bearer ${HACKATHON_LLM_API_KEY}" \
    "http://127.0.0.1:${VLM_GATE_PORT}/api/vlm/v1/models" >/dev/null 2>&1; then
    printf '  nginx VLM Gate pool (127.0.0.1:%d): HEALTHY\n' "$VLM_GATE_PORT"
  else
    printf '  nginx VLM Gate pool (127.0.0.1:%d): NOT READY\n' "$VLM_GATE_PORT"
  fi
  local hbin=""
  if hbin="$(resolve_hermes)"; then
    printf '  hermes CLI: %s\n' "$("$hbin" --version 2>/dev/null | head -n1)"
  else
    printf '  hermes CLI: not installed\n'
  fi

  local dname dpub dpriv durl
  local has_demo=0
  while IFS=$'\t' read -r dname dpub dpriv durl; do
    [ -n "$dname" ] || continue
    if [ "$has_demo" -eq 0 ]; then
      printf '\n=== Page-Serving Demo VMs ===\n'
      has_demo=1
    fi
    if [ -n "$durl" ] && "$curl_bin" -fsS --max-time 4 "${durl}/healthz" >/dev/null 2>&1; then
      printf '  %-26s %-32s /healthz: ok\n' "$dname" "$durl"
    else
      printf '  %-26s %-32s /healthz: NOT READY\n' "$dname" "${durl:-none}"
    fi
  done < <(discover_demo_rows)
}

_write_root_or_local_file() {
  local dst="$1"
  local mode="$2"
  local src="$3"
  local dir
  dir="$(dirname "$dst")"
  if mkdir -p "$dir" 2>/dev/null && [ -w "$dir" ]; then
    install -m "$mode" "$src" "$dst"
  else
    sudo mkdir -p "$dir"
    sudo install -m "$mode" "$src" "$dst"
  fi
}

compute_effective_vlm_cluster_url() {
  local urls=() part ip
  if [ -n "${VLM_CLUSTER_URL:-}" ]; then
    IFS=',' read -r -a urls <<<"$VLM_CLUSTER_URL"
  fi
  for ip in "$@"; do
    [ -n "$ip" ] && urls+=("http://${ip}:${VLM_GATE_PORT}")
  done
  local seen="" out=() u
  for part in ${urls[@]+"${urls[@]}"}; do
    u="${part%/}"
    [ -n "$u" ] || continue
    case ",$seen," in
      *,"$u",*) ;;
      *) seen="${seen:+$seen,}$u"; out+=("$u") ;;
    esac
  done
  local IFS=','
  printf '%s' "${out[*]:-}"
}

sync_workspace1_hybrid_gate() {
  # Args: 0 or more running Azure VLM GPU VM private IPs
  local eff_cluster
  eff_cluster="$(compute_effective_vlm_cluster_url "$@")"
  if [ -z "${AZURE_FOUNDRY_ENDPOINT:-}" ] && [ -z "$eff_cluster" ]; then
    return 0
  fi
  local f_name="${AZURE_FOUNDRY_NAME:-azure-ai-foundry}"
  local f_model="${AZURE_FOUNDRY_MODEL:-$MODEL_ID}"
  local f_models="${AZURE_FOUNDRY_MODELS:-$f_model}"

  if [ "$DRY_RUN" = "true" ]; then
    op_log "[dry-run] Would write $VLM_ETC_DIR/vlm-gate.env (0600) and $VLM_SYSTEMD_DIR/hackathon-vlm-{gate,bridge}.service for $f_name ($AZURE_FOUNDRY_ENDPOINT + ${eff_cluster:-no-cluster}, models=$f_models)"
    return 0
  fi

  local tmp_env tmp_gate tmp_bridge
  tmp_env="$(make_tmp_file)"
  tmp_gate="$(make_tmp_file)"
  tmp_bridge="$(make_tmp_file)"
  cat >"$tmp_env" <<EOF
VLM_GATE_TOKEN=${HACKATHON_LLM_API_KEY}
HACKATHON_LLM_API_KEY=${HACKATHON_LLM_API_KEY}
AZURE_AUTH_MODE=${AZURE_AUTH_MODE:-managed-identity}
AZURE_MANAGED_IDENTITY_CLIENT_ID=${AZURE_MANAGED_IDENTITY_CLIENT_ID:-}
AZURE_LOCATION=${AZURE_LOCATION}
AZURE_FOUNDRY_NAME=${f_name}
AZURE_FOUNDRY_ENDPOINT=${AZURE_FOUNDRY_ENDPOINT:-}
AZURE_FOUNDRY_API_KEY=${AZURE_FOUNDRY_API_KEY:-}
AZURE_FOUNDRY_MODEL=${f_model}
AZURE_FOUNDRY_MODELS=${f_models}
VLM_CLUSTER_URL=${eff_cluster}
VLM_CLUSTER_API_KEY=${VLM_CLUSTER_API_KEY:-}
EOF
  MODEL_ID="$f_model" render_foundry_gate_unit | sed "s|/etc/hackathon/vlm-gate.env|${VLM_ETC_DIR}/vlm-gate.env|g" >"$tmp_gate"
  MODEL_ID="$f_model" render_foundry_bridge_unit | sed "s|/etc/hackathon/vlm-gate.env|${VLM_ETC_DIR}/vlm-gate.env|g" >"$tmp_bridge"

  _write_root_or_local_file "$VLM_ETC_DIR/vlm-gate.env" 600 "$tmp_env"
  _write_root_or_local_file "$VLM_SYSTEMD_DIR/hackathon-vlm-gate.service" 644 "$tmp_gate"
  _write_root_or_local_file "$VLM_SYSTEMD_DIR/hackathon-vlm-bridge.service" 644 "$tmp_bridge"

  if [ "$SYSTEMCTL_CMD" != "true" ]; then
    bash -c "$SYSTEMCTL_CMD daemon-reload && $SYSTEMCTL_CMD enable --now hackathon-vlm-gate.service hackathon-vlm-bridge.service && $SYSTEMCTL_CMD restart hackathon-vlm-gate.service hackathon-vlm-bridge.service"
  fi
  op_log "Synced Workspace-1 VLM Gate ($f_name -> ${AZURE_FOUNDRY_ENDPOINT:-none}, cluster=${eff_cluster:-none}, models=$f_models)."
}

op_cmd_foundry_up() {
  op_load_sp
  local h100_ips=() name ip state
  while IFS=$'\t' read -r name ip state; do
    [ -n "$ip" ] && [ "$state" = "VM running" ] && h100_ips+=("$ip")
  done < <(discover_h100_names_and_ips)

  if [ -z "${AZURE_FOUNDRY_ENDPOINT:-}" ] && [ -z "${VLM_CLUSTER_URL:-}" ] && [ "${#h100_ips[@]}" -eq 0 ]; then
    die "Set AZURE_FOUNDRY_ENDPOINT and/or VLM_CLUSTER_URL in $STATE_DIR/azure.env (or run h100-up)"
  fi

  sync_workspace1_hybrid_gate ${h100_ips[@]+"${h100_ips[@]}"}
  reload_local_nginx_pool ${h100_ips[@]+"${h100_ips[@]}"}
  sync_local_hermes_config
  wait_for_vlm_gate_ready "127.0.0.1"
  refresh_bundle ${h100_ips[@]+"${h100_ips[@]}"}
}

op_cmd_h100_up() {
  op_load_sp
  ensure_network "VirtualNetwork"
  ensure_gpu_region_network

  local h100_ips=() i ip
  for ((i = 1; i <= H100_COUNT; i++)); do
    ip="$(create_h100_vm "$i")" || exit 1
    h100_ips+=("$ip")
  done

  local all_running_ips=() seen_ips="" name d_ip state
  while IFS=$'\t' read -r name d_ip state; do
    if [ -n "$d_ip" ] && [ "$state" = "VM running" ]; then
      case ",$seen_ips," in
        *,"$d_ip",*) ;;
        *) seen_ips="${seen_ips:+$seen_ips,}$d_ip"; all_running_ips+=("$d_ip") ;;
      esac
    fi
  done < <(discover_h100_names_and_ips)
  for ip in "${h100_ips[@]}"; do
    case ",$seen_ips," in
      *,"$ip",*) ;;
      *) seen_ips="${seen_ips:+$seen_ips,}$ip"; all_running_ips+=("$ip") ;;
    esac
  done

  if [ -n "${AZURE_FOUNDRY_ENDPOINT:-}" ] || [ -n "${VLM_CLUSTER_URL:-}" ]; then
    sync_workspace1_hybrid_gate "${all_running_ips[@]}"
  fi
  reload_local_nginx_pool "${all_running_ips[@]}"
  if [ -z "${AZURE_FOUNDRY_ENDPOINT:-}" ] || [ "${MODEL_ID_EXPLICIT:-false}" != "true" ]; then
    sync_local_hermes_config
  fi
  wait_for_vlm_gate_ready "${h100_ips[@]}"
  refresh_bundle "${all_running_ips[@]}"

  if [ "$DRY_RUN" != "true" ] && [ "$NO_WAIT" != "true" ]; then
    local hbin=""
    if hbin="$(resolve_hermes)"; then
      local reply
      reply="$(HERMES_HOME="$HERMES_HOME_DIR" "$hbin" chat -Q --provider vlm-gate -m "$MODEL_ID" \
        -q "Reply with exactly one word: HACKATHON_OK" 2>&1 || true)"
      if [[ "$reply" == *HACKATHON_OK* ]]; then
        op_log "Hermes CLI -> VLM Gate pool smoke check PASSED (HACKATHON_OK)."
      else
        warn "Hermes CLI smoke check did not return HACKATHON_OK yet (vLLM may still be warming up)."
      fi
    fi
  fi
  op_log "VLM GPU pool up (${#h100_ips[@]} node(s)): ${h100_ips[*]}"
}

op_cmd_h100_stop() {
  op_load_sp
  local count=0 name ip state
  while IFS=$'\t' read -r name ip state; do
    [ -n "$name" ] || continue
    op_log "Deallocating $name (stops GPU billing, keeps cached weights on disk)..."
    az_cmd vm deallocate --resource-group "$AZURE_RESOURCE_GROUP" --name "$name" --no-wait --output none
    count=$((count + 1))
  done < <(discover_h100_names_and_ips)
  if [ "$count" -eq 0 ]; then
    op_log "No H100 VMs found to deallocate."
  else
    if [ -n "${AZURE_FOUNDRY_ENDPOINT:-}" ] || [ -n "${VLM_CLUSTER_URL:-}" ]; then
      sync_workspace1_hybrid_gate
    fi
    reload_local_nginx_pool
    op_log "Deallocation requested for $count H100 VM(s)."
  fi
}

op_cmd_h100_start() {
  op_load_sp
  local started_ips=() name ip state
  while IFS=$'\t' read -r name ip state; do
    [ -n "$name" ] || continue
    op_log "Starting $name..."
    az_cmd vm start --resource-group "$AZURE_RESOURCE_GROUP" --name "$name" --output none
    if [ "$DRY_RUN" = "true" ]; then
      started_ips+=("$ip")
    else
      local az cur_ip
      az="$(resolve_az)"
      cur_ip="$("$az" vm list-ip-addresses --resource-group "$AZURE_RESOURCE_GROUP" --name "$name" \
        --query '[0].virtualMachine.network.privateIpAddresses[0]' -o tsv 2>/dev/null || true)"
      [ -n "$cur_ip" ] && started_ips+=("$cur_ip")
    fi
  done < <(discover_h100_names_and_ips)
  [ "${#started_ips[@]}" -gt 0 ] || die "No H100 VMs found in $AZURE_RESOURCE_GROUP - run h100-up first."
  if [ -n "${AZURE_FOUNDRY_ENDPOINT:-}" ] || [ -n "${VLM_CLUSTER_URL:-}" ]; then
    sync_workspace1_hybrid_gate "${started_ips[@]}"
  fi
  reload_local_nginx_pool "${started_ips[@]}"
  wait_for_vlm_gate_ready "${started_ips[@]}"
  op_log "Started ${#started_ips[@]} H100 VM(s): ${started_ips[*]}"
}

op_cmd_demo_up() {
  op_load_sp
  local ws1_priv="" ws3_priv="" wname wrole wpub wpriv
  while IFS=$'\t' read -r wname wrole wpub wpriv; do
    [ -n "$wname" ] || continue
    if [ -z "$ws1_priv" ] || [ "$wname" = "vm-hackathon-workspace-1" ]; then
      ws1_priv="$wpriv"
    fi
    if [ "$wrole" = "workspace-agent" ] || [ "$wname" = "vm-hackathon-workspace-3" ]; then
      ws3_priv="$wpriv"
    fi
  done < <(discover_workspace_rows)
  [ -n "$ws3_priv" ] || ws3_priv="$ws1_priv"

  create_demo_fleet "VirtualNetwork" "$ws1_priv" "$ws3_priv"

  local h100_ips=() name ip state
  while IFS=$'\t' read -r name ip state; do
    [ -n "$ip" ] && h100_ips+=("$ip")
  done < <(discover_h100_names_and_ips)
  refresh_bundle ${h100_ips[@]+"${h100_ips[@]}"}

  local drow dname dpub dpriv durl
  for drow in "${CREATED_DEMO_LINES[@]}"; do
    IFS=$'\t' read -r dname dpub dpriv durl <<<"$drow"
    op_log "Demo VM ${dname} up: ${durl} (IP: ${dpub}, priv: ${dpriv})"
  done
}

op_cmd_demo_deploy() {
  op_load_sp
  local demo_rows=() dline
  while IFS= read -r dline; do
    [ -n "$dline" ] && demo_rows+=("$dline")
  done < <(discover_demo_rows)
  [ "${#demo_rows[@]}" -gt 0 ] || die "No Demo VMs found - run 'scripts/operator.sh demo-up' first."

  local ssh_bin="${SSH_BIN:-ssh}"
  # shellcheck disable=SC2016
  local remote_cmd='set -euo pipefail; cd /srv/hackathon; git pull --ff-only; export PATH="$HOME/.local/bin:$PATH"; uv sync; uv run python scripts/build_site.py; docker compose -f docker/docker-compose.dashboard.yml -f docker/docker-compose.standalone.yml --env-file /etc/hackathon/demo.env up -d --build'

  local dname dpub dpriv durl
  for dline in "${demo_rows[@]}"; do
    IFS=$'\t' read -r dname dpub dpriv durl <<<"$dline"
    if [ "$DRY_RUN" = "true" ]; then
      op_log "[dry-run] Would SSH over private VNet (${ADMIN_USER}@${dpriv}) to ${dname} and run: $remote_cmd"
      continue
    fi
    op_log "Deploying latest ${REPO_BRANCH} to ${dname} over private VNet (${dpriv})..."
    "$ssh_bin" -o BatchMode=yes -o StrictHostKeyChecking=accept-new -i "$SSH_KEY_PATH" \
      "${ADMIN_USER}@${dpriv}" "$remote_cmd"
    op_log "Deploy finished on ${dname} (${durl})."
  done
}

op_cmd_team_bundle() {
  op_load_sp
  local h100_ips=() name ip state
  while IFS=$'\t' read -r name ip state; do
    [ -n "$ip" ] && h100_ips+=("$ip")
  done < <(discover_h100_names_and_ips)
  refresh_bundle ${h100_ips[@]+"${h100_ips[@]}"}
  local ws1_pub="" wname wrole wpub wpriv
  while IFS=$'\t' read -r wname wrole wpub wpriv; do
    if [ -z "$ws1_pub" ] || [ "$wname" = "vm-hackathon-workspace-1" ]; then
      ws1_pub="$wpub"
    fi
  done < <(discover_workspace_rows)
  op_log "Team bundle ready at $STATE_DIR/team-handoff/"
  op_log "Teammates on Windows can fetch it with:"
  op_log "  scp -r -i %USERPROFILE%\\.ssh\\hackathon_ed25519 ${ADMIN_USER}@${ws1_pub:-<WORKSPACE_1_IP>}:~/.config/hackathon/azure-cloud/team-handoff ."
}

op_cmd_teardown() {
  op_load_sp
  if [ "$KEEP_WORKSPACE" = "true" ]; then
    local name ip state
    while IFS=$'\t' read -r name ip state; do
      [ -n "$name" ] || continue
      op_log "Deleting H100 VM $name..."
      az_cmd vm delete --resource-group "$AZURE_RESOURCE_GROUP" --name "$name" --yes --no-wait --output none
    done < <(discover_h100_names_and_ips)
    local dname dpub dpriv durl
    while IFS=$'\t' read -r dname dpub dpriv durl; do
      [ -n "$dname" ] || continue
      op_log "Deleting Demo VM $dname..."
      az_cmd vm delete --resource-group "$AZURE_RESOURCE_GROUP" --name "$dname" --yes --no-wait --output none
    done < <(discover_demo_rows)
    if [ -n "${AZURE_FOUNDRY_ENDPOINT:-}" ] || [ -n "${VLM_CLUSTER_URL:-}" ]; then
      sync_workspace1_hybrid_gate
    fi
    reload_local_nginx_pool
    op_log "Deleted H100 and Demo VMs (kept Workspace VMs)."
  else
    op_log "Deleting entire Resource Group $AZURE_RESOURCE_GROUP..."
    az_cmd group delete --name "$AZURE_RESOURCE_GROUP" --yes --no-wait
    op_log "Full teardown initiated for $AZURE_RESOURCE_GROUP."
  fi
}

# ---- Parse arguments ----
[ $# -ge 1 ] || { op_usage >&2; exit 2; }
OP_CMD="$1"
shift

case "$OP_CMD" in
  -h|--help) op_usage; exit 0 ;;
  status|foundry-up|gate-up|h100-up|h100-stop|h100-start|demo-up|web-up|demo-deploy|web-deploy|team-bundle|teardown) ;;
  *) op_usage >&2; die "Unknown operator command: $OP_CMD" ;;
esac

while [ $# -gt 0 ]; do
  case "$1" in
    --state-dir) STATE_DIR="$2"; shift 2 ;;
    --count)
      if [ "$OP_CMD" = "demo-up" ] || [ "$OP_CMD" = "web-up" ]; then DEMO_COUNT="$2"; else H100_COUNT="$2"; fi
      shift 2
      ;;
    --sku)
      if [ "$OP_CMD" = "demo-up" ] || [ "$OP_CMD" = "web-up" ]; then DEMO_SKU="$2"; else H100_SKU="$2"; fi
      shift 2
      ;;
    --location|--gpu-location) GPU_LOCATION="$2"; shift 2 ;;
    --model) MODEL_ID="$2"; MODEL_ID_EXPLICIT="true"; shift 2 ;;
    --spot) H100_SPOT="true"; shift ;;
    --max-model-len) MAX_MODEL_LEN="$2"; shift 2 ;;
    --hf-token) HF_TOKEN="$2"; shift 2 ;;
    --domains|--domain|--demo-domains) DEMO_DOMAINS="$2"; shift 2 ;;
    --model-domain) MODEL_DOMAIN="$2"; shift 2 ;;
    --no-wait) NO_WAIT="true"; shift ;;
    --keep-workspace) KEEP_WORKSPACE="true"; shift ;;
    --local) LOCAL_ONLY="true"; shift ;;
    --dry-run) DRY_RUN="true"; shift ;;
    -h|--help) op_usage; exit 0 ;;
    *) die "Unknown option: $1" ;;
  esac
done

[[ "$H100_COUNT" =~ ^[1-9][0-9]*$ ]] || die "--count must be a positive integer (got: $H100_COUNT)"
[[ "$DEMO_COUNT" =~ ^[1-9][0-9]*$ ]] || die "--count must be a positive integer (got: $DEMO_COUNT)"
[[ "$MAX_MODEL_LEN" =~ ^[1-9][0-9]*$ ]] || die "--max-model-len must be a positive integer (got: $MAX_MODEL_LEN)"

case "$OP_CMD" in
  status) op_cmd_status ;;
  foundry-up|gate-up) op_cmd_foundry_up ;;
  h100-up) op_cmd_h100_up ;;
  h100-stop) op_cmd_h100_stop ;;
  h100-start) op_cmd_h100_start ;;
  demo-up|web-up) op_cmd_demo_up ;;
  demo-deploy|web-deploy) op_cmd_demo_deploy ;;
  team-bundle) op_cmd_team_bundle ;;
  teardown) op_cmd_teardown ;;
esac
