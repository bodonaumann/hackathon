#!/usr/bin/env bash
# operator.sh — Workspace-VM operator CLI for managing the hackathon Azure stack.
#
# Run this script FROM inside vm-hackathon-workspace (the control-plane base created by
# `scripts/azure-hackathon-setup.sh bootstrap-workspace`). It authenticates to Azure using
# the RG-scoped Service Principal in ~/.config/hackathon/azure-cloud/azure.env and manages
# H100 GPU VMs, local nginx load balancing, Hermes CLI config, Web VM, and team handoff.
set -euo pipefail

OP_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=scripts/azure-hackathon-setup.sh
source "$OP_SCRIPT_DIR/azure-hackathon-setup.sh"

NGINX_CONF_PATH="${NGINX_CONF_PATH:-/etc/nginx/conf.d/hackathon-vllm.conf}"
NGINX_RELOAD_CMD="${NGINX_RELOAD_CMD:-sudo /usr/sbin/nginx -t && sudo /usr/bin/systemctl reload nginx}"
HERMES_HOME_DIR="${HERMES_HOME_DIR:-$HOME/.hermes}"
NO_WAIT="false"
KEEP_WORKSPACE="false"
LOCAL_ONLY="false"

op_usage() {
  cat <<'EOF'
Usage: scripts/operator.sh <command> [options]

Run from inside vm-hackathon-workspace (created via azure-hackathon-setup.sh bootstrap-workspace).

Commands:
  status        Show live Azure VM states, H100 vLLM health (private VNet), nginx pool, Hermes CLI, and Web VM.
                Pass --local on the repository machine (e.g. hp04) to verify local components without Azure login.
  h100-up       Provision/scale H100 GPU VM(s), wait for vLLM readiness, reload local nginx pool, update Hermes config,
                and refresh the Windows team handoff bundle.
  h100-stop     Deallocate all H100 GPU VMs to stop GPU billing (keeps disks & cached HuggingFace model weights).
  h100-start    Start all deallocated H100 GPU VMs and reload local nginx pool.
  web-up        Provision vm-hackathon-web (serving the dashboard over Caddy HTTPS / HTTP) & refresh team handoff.
  web-deploy    SSH over private VNet to vm-hackathon-web, git pull, rebuild static site, restart Docker stack, verify.
  team-bundle   Regenerate ~/.config/hackathon/azure-cloud/team-handoff/ (endpoints.json + connect-windows.ps1)
                and print copy instructions for Windows teammates.
  teardown      Destroy Azure resources (--keep-workspace deletes H100s + Web VM only; default deletes entire RG).

Options:
  --state-dir PATH       Secret/state dir (default: ~/.config/hackathon/azure-cloud)
  --count N              Number of H100 VMs for h100-up (default: 1)
  --sku SKU              VM SKU override (H100 for h100-up; Web VM for web-up)
  --model ID             HuggingFace model ID for vLLM + Hermes (default: Qwen/Qwen3-32B-FP8)
  --spot                 Use Azure Spot priority for H100 VMs
  --max-model-len N      vLLM --max-model-len (default: 32768)
  --hf-token TOKEN       Optional HuggingFace token for gated models
  --domain HOST          Public DNS domain for Web VM automatic HTTPS (web-up / team-bundle)
  --model-domain HOST    Optional public DNS domain for Workspace HTTPS model gateway
  --no-wait              Skip waiting for H100 vLLM /v1/models readiness after VM creation
  --keep-workspace       (teardown) Keep vm-hackathon-workspace; delete only H100 & Web VMs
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
    SSH_KEY_PATH="${SSH_KEY_PATH:-$STATE_DIR/hackathon_ed25519}"
  else
    load_env_file
  fi
  sp_login
}

list_role_vms_json() {
  # Returns JSON array of VMs in $AZURE_RESOURCE_GROUP with name, powerState, privateIps, publicIps, tags
  local az
  az="$(resolve_az)"
  "$az" vm list -d --resource-group "$AZURE_RESOURCE_GROUP" -o json
}

get_vm_public_ip() {
  local vm_name="$1"
  if [ "$DRY_RUN" = "true" ]; then
    case "$vm_name" in
      vm-hackathon-workspace) printf '20.0.0.10' ;;
      vm-hackathon-web) printf '20.0.0.20' ;;
      *) printf '' ;;
    esac
    return 0
  fi
  local az
  az="$(resolve_az)"
  "$az" vm list-ip-addresses --resource-group "$AZURE_RESOURCE_GROUP" --name "$vm_name" \
    --query '[0].virtualMachine.network.publicIpAddresses[0].ipAddress' -o tsv 2>/dev/null || true
}

get_vm_private_ip() {
  local vm_name="$1"
  if [ "$DRY_RUN" = "true" ]; then
    printf '10.42.1.50'
    return 0
  fi
  local az
  az="$(resolve_az)"
  "$az" vm list-ip-addresses --resource-group "$AZURE_RESOURCE_GROUP" --name "$vm_name" \
    --query '[0].virtualMachine.network.privateIpAddresses[0]' -o tsv 2>/dev/null || true
}

discover_h100_names_and_ips() {
  # Prints "name<TAB>private_ip<TAB>power_state" for every H100 VM in the RG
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

reload_local_nginx_pool() {
  local ips=("$@")
  local conf
  conf="$(render_nginx_upstream ${ips[@]+"${ips[@]}"})"
  if [ "$DRY_RUN" = "true" ]; then
    op_log "[dry-run] Would write $NGINX_CONF_PATH for H100 pool (${ips[*]:-empty}) and run: $NGINX_RELOAD_CMD"
    return 0
  fi
  local tmp_conf
  tmp_conf="$(make_tmp_file)"
  printf '%s\n' "$conf" >"$tmp_conf"
  chmod 644 "$tmp_conf"
  mkdir -p "$(dirname "$NGINX_CONF_PATH")"
  mv "$tmp_conf" "$NGINX_CONF_PATH"
  bash -c "$NGINX_RELOAD_CMD"
  op_log "Reloaded local nginx H100 pool ($NGINX_CONF_PATH) -> ${ips[*]:-none}"
}

sync_local_hermes_config() {
  if [ "$DRY_RUN" = "true" ]; then
    op_log "[dry-run] Would update $HERMES_HOME_DIR/config.yaml (model=$MODEL_ID) and .env"
    return 0
  fi
  mkdir -p "$HERMES_HOME_DIR"
  chmod 700 "$HERMES_HOME_DIR"
  render_hermes_config "http://127.0.0.1:8000/v1" "$MODEL_ID" "HACKATHON_LLM_API_KEY" >"$HERMES_HOME_DIR/config.yaml"
  printf 'HACKATHON_LLM_API_KEY=%s\n' "$HACKATHON_LLM_API_KEY" >"$HERMES_HOME_DIR/.env"
  chmod 600 "$HERMES_HOME_DIR/config.yaml" "$HERMES_HOME_DIR/.env"
  op_log "Updated Hermes CLI config ($HERMES_HOME_DIR/config.yaml) for model $MODEL_ID."
}

wait_for_vllm_ready() {
  local ips=("$@")
  if [ "$DRY_RUN" = "true" ] || [ "$NO_WAIT" = "true" ] || [ "${#ips[@]}" -eq 0 ]; then
    return 0
  fi
  local curl_bin="${CURL_BIN:-curl}"
  local max_tries="${VLLM_WAIT_TRIES:-120}"
  local sleep_sec="${VLLM_WAIT_SLEEP:-5}"
  op_log "Waiting for vLLM /v1/models on private VNet (${ips[*]})..."
  local attempt ip
  for attempt in $(seq 1 "$max_tries"); do
    for ip in "${ips[@]}"; do
      if "$curl_bin" -fsS --max-time 4 -H "Authorization: Bearer ${HACKATHON_LLM_API_KEY}" \
        "http://${ip}:8000/v1/models" >/dev/null 2>&1; then
        op_log "H100 vLLM ready at http://${ip}:8000/v1 (attempt ${attempt}/${max_tries})."
        return 0
      fi
    done
    sleep "$sleep_sec"
  done
  warn "Timed out waiting for vLLM /v1/models (first boot downloads weights — check: ssh ${ADMIN_USER}@${ips[0]} 'sudo docker logs --tail 30 hackathon-vllm')"
}

refresh_bundle() {
  local h100_ips=("$@")
  local ws_ip web_ip
  ws_ip="$(get_vm_public_ip vm-hackathon-workspace)"
  web_ip="$(get_vm_public_ip vm-hackathon-web)"
  [ -n "$ws_ip" ] || ws_ip="<WORKSPACE_PUBLIC_IP>"
  write_team_handoff "$ws_ip" "$web_ip" ${h100_ips[@]+"${h100_ips[@]}"}
}

op_cmd_status() {
  if [ "$LOCAL_ONLY" = "true" ]; then
    cmd_verify_local
    return 0
  fi
  op_load_sp
  local curl_bin="${CURL_BIN:-curl}"
  local vms_json
  if [ "$DRY_RUN" = "true" ]; then
    op_log "[dry-run] Would query Azure VMs in $AZURE_RESOURCE_GROUP and probe H100s, local nginx, Hermes CLI, and Web VM."
    return 0
  fi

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
    priv = vm.get("privateIps") or "-"
    pub = vm.get("publicIps") or "-"
    print(f"  {name:26s} role={role:10s} size={size:24s} state={state:15s} priv={priv:14s} pub={pub}")
PY

  printf '\n=== H100 vLLM Endpoints (private VNet) ===\n'
  local name ip state
  while IFS=$'\t' read -r name ip state; do
    [ -n "$name" ] || continue
    if [ -n "$ip" ] && "$curl_bin" -fsS --max-time 3 -H "Authorization: Bearer ${HACKATHON_LLM_API_KEY}" \
      "http://${ip}:8000/v1/models" >/dev/null 2>&1; then
      printf '  %-24s http://%s:8000/v1  HEALTHY\n' "$name" "$ip"
    else
      printf '  %-24s http://%s:8000/v1  NOT READY (%s)\n' "$name" "${ip:-none}" "$state"
    fi
  done < <(discover_h100_names_and_ips)

  printf '\n=== Local Workspace Proxy & Hermes CLI ===\n'
  if "$curl_bin" -fsS --max-time 3 -H "Authorization: Bearer ${HACKATHON_LLM_API_KEY}" \
    "http://127.0.0.1:8000/v1/models" >/dev/null 2>&1; then
    printf '  nginx pool (127.0.0.1:8000): HEALTHY\n'
  else
    printf '  nginx pool (127.0.0.1:8000): NOT READY\n'
  fi
  local hbin=""
  if hbin="$(resolve_hermes)"; then
    printf '  hermes CLI: %s\n' "$("$hbin" --version 2>/dev/null | head -n1)"
  else
    printf '  hermes CLI: not installed\n'
  fi

  local web_ip
  web_ip="$(get_vm_public_ip vm-hackathon-web)"
  if [ -n "$web_ip" ]; then
    local web_probe_url="http://${web_ip}"
    [ -n "$WEB_DOMAIN" ] && web_probe_url="https://${WEB_DOMAIN}"
    printf '\n=== Page-Serving Web VM (%s) ===\n' "$web_probe_url"
    if "$curl_bin" -fsS --max-time 4 "${web_probe_url}/healthz" >/dev/null 2>&1; then
      printf '  /healthz: ok\n'
    else
      printf '  /healthz: NOT READY\n'
    fi
  fi
}

op_cmd_h100_up() {
  op_load_sp
  local cidr="VirtualNetwork"
  ensure_network "$cidr"

  local h100_ips=() i ip
  for ((i = 1; i <= H100_COUNT; i++)); do
    ip="$(create_h100_vm "$i")"
    h100_ips+=("$ip")
  done

  reload_local_nginx_pool "${h100_ips[@]}"
  sync_local_hermes_config
  wait_for_vllm_ready "${h100_ips[@]}"
  refresh_bundle "${h100_ips[@]}"

  if [ "$DRY_RUN" != "true" ] && [ "$NO_WAIT" != "true" ]; then
    local hbin=""
    if hbin="$(resolve_hermes)"; then
      local reply
      reply="$(HERMES_HOME="$HERMES_HOME_DIR" "$hbin" chat -Q --provider h100-cluster -m "$MODEL_ID" \
        -q "Reply with exactly one word: HACKATHON_OK" 2>&1 || true)"
      if [[ "$reply" == *HACKATHON_OK* ]]; then
        op_log "Hermes CLI -> local nginx -> H100 pool smoke check PASSED (HACKATHON_OK)."
      else
        warn "Hermes CLI smoke check did not return HACKATHON_OK yet (vLLM may still be warming up)."
      fi
    fi
  fi
  op_log "H100 pool up (${#h100_ips[@]} node(s)): ${h100_ips[*]}"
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
    ip="$(get_vm_private_ip "$name")"
    [ -n "$ip" ] && started_ips+=("$ip")
  done < <(discover_h100_names_and_ips)
  [ "${#started_ips[@]}" -gt 0 ] || die "No H100 VMs found in $AZURE_RESOURCE_GROUP — run h100-up first."
  reload_local_nginx_pool "${started_ips[@]}"
  wait_for_vllm_ready "${started_ips[@]}"
  op_log "Started ${#started_ips[@]} H100 VM(s): ${started_ips[*]}"
}

op_cmd_web_up() {
  op_load_sp
  local web_ip
  web_ip="$(create_web_vm "VirtualNetwork")"
  local h100_ips=() name ip state
  while IFS=$'\t' read -r name ip state; do
    [ -n "$ip" ] && h100_ips+=("$ip")
  done < <(discover_h100_names_and_ips)
  refresh_bundle ${h100_ips[@]+"${h100_ips[@]}"}
  op_log "Web VM up: ${WEB_DOMAIN:+https://$WEB_DOMAIN (point DNS A-record -> $web_ip)}${WEB_DOMAIN:-http://$web_ip}"
}

op_cmd_web_deploy() {
  op_load_sp
  local web_priv
  web_priv="$(get_vm_private_ip vm-hackathon-web)"
  [ -n "$web_priv" ] || die "vm-hackathon-web not found — run 'scripts/operator.sh web-up' first."
  local ssh_bin="${SSH_BIN:-ssh}"
  # shellcheck disable=SC2016
  local remote_cmd='set -euo pipefail; cd /srv/hackathon; git pull --ff-only; export PATH="$HOME/.local/bin:$PATH"; uv sync; uv run python scripts/build_site.py; docker compose -f docker/docker-compose.dashboard.yml -f docker/docker-compose.standalone.yml --env-file /etc/hackathon/demo.env up -d --build'
  if [ "$DRY_RUN" = "true" ]; then
    op_log "[dry-run] Would SSH over private VNet (${ADMIN_USER}@${web_priv}) and run: $remote_cmd"
    return 0
  fi
  op_log "Deploying latest main to vm-hackathon-web over private VNet (${web_priv})..."
  "$ssh_bin" -o BatchMode=yes -o StrictHostKeyChecking=accept-new -i "$SSH_KEY_PATH" \
    "${ADMIN_USER}@${web_priv}" "$remote_cmd"
  op_log "Web deploy finished on vm-hackathon-web (${web_priv})."
}

op_cmd_team_bundle() {
  op_load_sp
  local h100_ips=() name ip state
  while IFS=$'\t' read -r name ip state; do
    [ -n "$ip" ] && h100_ips+=("$ip")
  done < <(discover_h100_names_and_ips)
  refresh_bundle ${h100_ips[@]+"${h100_ips[@]}"}
  local ws_ip
  ws_ip="$(get_vm_public_ip vm-hackathon-workspace)"
  op_log "Team bundle ready at $STATE_DIR/team-handoff/"
  op_log "Teammates on Windows can fetch it with:"
  op_log "  scp -r -i %USERPROFILE%\\.ssh\\hackathon_ed25519 ${ADMIN_USER}@${ws_ip:-<WORKSPACE_IP>}:~/.config/hackathon/azure-cloud/team-handoff ."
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
    if [ "$DRY_RUN" = "true" ] || [ -n "$(get_vm_private_ip vm-hackathon-web)" ]; then
      op_log "Deleting Web VM vm-hackathon-web..."
      az_cmd vm delete --resource-group "$AZURE_RESOURCE_GROUP" --name vm-hackathon-web --yes --no-wait --output none
    fi
    reload_local_nginx_pool
    op_log "Deleted H100 and Web VMs (kept vm-hackathon-workspace)."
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
  status|h100-up|h100-stop|h100-start|web-up|web-deploy|team-bundle|teardown) ;;
  *) op_usage >&2; die "Unknown operator command: $OP_CMD" ;;
esac

while [ $# -gt 0 ]; do
  case "$1" in
    --state-dir) STATE_DIR="$2"; shift 2 ;;
    --count) H100_COUNT="$2"; shift 2 ;;
    --sku)
      if [ "$OP_CMD" = "web-up" ]; then WEB_SKU="$2"; else H100_SKU="$2"; fi
      shift 2
      ;;
    --model) MODEL_ID="$2"; shift 2 ;;
    --spot) H100_SPOT="true"; shift ;;
    --max-model-len) MAX_MODEL_LEN="$2"; shift 2 ;;
    --hf-token) HF_TOKEN="$2"; shift 2 ;;
    --domain) WEB_DOMAIN="$2"; shift 2 ;;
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
[[ "$MAX_MODEL_LEN" =~ ^[1-9][0-9]*$ ]] || die "--max-model-len must be a positive integer (got: $MAX_MODEL_LEN)"

case "$OP_CMD" in
  status) op_cmd_status ;;
  h100-up) op_cmd_h100_up ;;
  h100-stop) op_cmd_h100_stop ;;
  h100-start) op_cmd_h100_start ;;
  web-up) op_cmd_web_up ;;
  web-deploy) op_cmd_web_deploy ;;
  team-bundle) op_cmd_team_bundle ;;
  teardown) op_cmd_teardown ;;
esac
