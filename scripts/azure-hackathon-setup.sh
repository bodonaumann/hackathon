#!/usr/bin/env bash
# azure-hackathon-setup.sh - Provision a clean Azure account for the hackathon:
#   1. init-key            : (Admin login) Create RG + scoped Service Principal API key + SSH key + VLM gate & workspace agent keys.
#   2. bootstrap-workspace : (SP API key ONLY) Create VNet, NSGs, and 3 Workspace VMs (2 team/operator workspaces + 1 dedicated
#                            Hermes Agent workspace), each with the GitHub repo + Hermes CLI configured for vlm-gate.
#   3. provision           : (SP API key ONLY) One-shot provision of VNet, VLM GPU VM(s) behind vlm-gate, 3 Workspace VMs,
#                            optional 3 Demo VMs serving the dashboard, and Windows team handoff bundle.
#   4. all                 : Run init-key then provision end-to-end.
#   5. scale-h100          : (SP API key) Add VLM H100 GPU VM(s) and refresh Workspace-1 nginx vlm-gate pool.
#   6. demo / web          : (SP API key) Provision/update the 3 page-serving Demo VMs.
#   7. verify-local        : Prove workspace + Hermes CLI -> vlm-gate + standalone Compose + live dashboard on this machine.
#   8. teardown            : (SP API key) Delete the hackathon Resource Group and all Azure VMs/disks/IPs.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

# Defaults (override via CLI flags or environment variables)
STATE_DIR="${HACKATHON_AZURE_STATE_DIR:-$HOME/.config/hackathon/azure-cloud}"
AZURE_RESOURCE_GROUP="${AZURE_RESOURCE_GROUP:-rg-hackathon}"
AZURE_LOCATION="${AZURE_LOCATION:-eastus2}"
SP_NAME="${SP_NAME:-sp-hackathon-ops}"
ADMIN_USER="${ADMIN_USER:-hackathon}"
REPO_URL="${REPO_URL:-https://github.com/bodonaumann/hackathon.git}"
REPO_BRANCH="${REPO_BRANCH:-main}"

# Quota-aware defaults: 3x D2s_v6 (6/10 Dsv6 vCPUs) + 3x D2ds_v6 (6/10 Ddsv6 vCPUs) + 1x NCC40ads_H100_v5 (40/40 NCCads vCPUs)
WORKSPACE_SKU="${WORKSPACE_SKU:-Standard_D2s_v6}"
WORKSPACE_COUNT="${WORKSPACE_COUNT:-3}"
H100_SKU="${H100_SKU:-Standard_NCC40ads_H100_v5}"
H100_COUNT="${H100_COUNT:-1}"
H100_SPOT="${H100_SPOT:-false}"
GPU_LOCATION="${GPU_LOCATION:-}"
DEMO_SKU="${DEMO_SKU:-${WEB_SKU:-Standard_D2ds_v6}}"
DEMO_COUNT="${DEMO_COUNT:-3}"
WITH_DEMO="${WITH_DEMO:-${WITH_WEB:-false}}"
DEMO_DOMAINS="${DEMO_DOMAINS:-${WEB_DOMAIN:-}}"
MODEL_DOMAIN="${MODEL_DOMAIN:-}"

MODEL_ID="${MODEL_ID:-Qwen/Qwen3-32B-FP8}"
MODEL_ID_EXPLICIT="${MODEL_ID_EXPLICIT:-false}"
VLLM_IMAGE="${VLLM_IMAGE:-vllm/vllm-openai:latest}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-32768}"
HF_TOKEN="${HF_TOKEN:-}"
ALLOWED_CIDR="${ALLOWED_CIDR:-}"

AZURE_AUTH_MODE="${AZURE_AUTH_MODE:-service-principal}"
AZURE_MANAGED_IDENTITY_ID="${AZURE_MANAGED_IDENTITY_ID:-}"
AZURE_MANAGED_IDENTITY_CLIENT_ID="${AZURE_MANAGED_IDENTITY_CLIENT_ID:-}"
AZURE_FOUNDRY_NAME="${AZURE_FOUNDRY_NAME:-}"
AZURE_FOUNDRY_ENDPOINT="${AZURE_FOUNDRY_ENDPOINT:-}"
AZURE_FOUNDRY_API_KEY="${AZURE_FOUNDRY_API_KEY:-}"
AZURE_FOUNDRY_MODEL="${AZURE_FOUNDRY_MODEL:-}"
AZURE_FOUNDRY_MODELS="${AZURE_FOUNDRY_MODELS:-}"
VLM_GPU_MODEL="${VLM_GPU_MODEL:-}"
VLM_CLUSTER_URL="${VLM_CLUSTER_URL:-}"
VLM_CLUSTER_API_KEY="${VLM_CLUSTER_API_KEY:-}"

VM_IMAGE="${VM_IMAGE:-Canonical:ubuntu-24_04-lts:server:latest}"
VNET_NAME="${VNET_NAME:-vnet-hackathon}"
SUBNET_NAME="${SUBNET_NAME:-snet-main}"

VLM_GATE_PORT=8787
VLM_FOUNDRY_BRIDGE_PORT="${VLM_FOUNDRY_BRIDGE_PORT:-8788}"
VLM_RAW_GATE_PORT=11435
WORKSPACE_AGENT_PORT=8790

DRY_RUN="false"
LOCAL_MODEL_API="${LOCAL_MODEL_API:-http://172.16.62.253:8787/api/vlm/v1}"
LOCAL_MODEL_ID="${LOCAL_MODEL_ID:-}"
LOCAL_MODEL_KEY_FILE="${LOCAL_MODEL_KEY_FILE:-$HOME/.config/vlm-cli-poc.env}"
LOCAL_WEB_URL="${LOCAL_WEB_URL:-https://hackathon.naumann.cloud}"

SESSION_TMP_ROOT="${HACKATHON_TMP_ROOT:-$HOME/.cache/hackathon-azure-tmp}/run-$$"
cleanup() {
  if [ "${BASHPID:-$$}" = "$$" ] && [ -n "${SESSION_TMP_ROOT:-}" ]; then
    rm -rf "$SESSION_TMP_ROOT" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

log() { printf '[azure-hackathon] %s\n' "$*" >&2; }
warn() { printf '[azure-hackathon] WARN: %s\n' "$*" >&2; }
die() { printf '[azure-hackathon] ERROR: %s\n' "$*" >&2; exit 1; }

usage() {
  cat <<'EOF'
Usage: scripts/azure-hackathon-setup.sh <command> [options]

Commands:
  init-key            Create RG, scoped Service Principal (API key), SSH key, VLM gate key, and workspace agent key.
  bootstrap-workspace Recommended: use SP API key to create VNet, NSGs, and 3 Workspace VMs (2 operator/team workspaces +
                      1 dedicated Hermes Agent workspace), each with /srv/hackathon + Hermes CLI wired to vlm-gate.
  provision           One-shot fallback: create VNet, VLM H100 VM(s), 3 Workspace VMs, optional 3 Demo VMs, and team bundle.
  all                 Run init-key followed by provision.
  scale-h100          Ensure --h100-count VLM H100 VMs exist and refresh Workspace-1 nginx vlm-gate pool.
  demo (or web)       Provision only the 3 page-serving Demo VMs (uses SP API key).
  verify-local        Prove workspace, Hermes CLI -> vlm-gate endpoint, standalone Compose, and live page on this machine.
  teardown            Delete the Resource Group and all Azure resources (uses SP API key).

Options:
  --state-dir PATH       Local secret/state dir outside git (default: ~/.config/hackathon/azure-cloud)
  --rg NAME              Azure Resource Group (default: rg-hackathon)
  --location REGION      Azure region (default: eastus2; also check centralus, swedencentral, westeurope)
  --sp-name NAME         Service Principal display name (default: sp-hackathon-ops)
  --admin-user USER      Linux VM admin username (default: hackathon)
  --repo-url URL         Central git repo URL (default: https://github.com/bodonaumann/hackathon.git)
  --repo-branch BRANCH   Git branch to check out on VMs (default: main)
  --workspace-sku SKU    Workspace VM SKU (default: Standard_D2s_v6)
  --workspace-count N    Number of Workspace VMs (default: 3; #1=#2 team/operator, #3 dashboard Hermes Agent runner)
  --h100-sku SKU         VLM GPU VM SKU (default: Standard_NCC40ads_H100_v5; non-confidential: Standard_NC40ads_H100_v5)
  --h100-count N         Number of VLM H100 VMs to spin up (default: 1)
  --spot                 Use Azure Spot priority for H100 VMs
  --model ID             HuggingFace model ID for vLLM + vlm-gate (default: Qwen/Qwen3-32B-FP8)
  --vllm-image IMAGE     vLLM container image (default: vllm/vllm-openai:latest)
  --max-model-len N      vLLM --max-model-len (default: 32768)
  --hf-token TOKEN       Optional HuggingFace token for gated models
  --with-demo            Also provision the 3 dedicated page-serving Demo VMs (alias: --with-web)
  --demo-sku SKU         Demo VM SKU (default: Standard_D2ds_v6; alias: --web-sku)
  --demo-count N         Number of Demo VMs (default: 3)
  --demo-domains CSV     Comma-separated public DNS domains for Demo VMs 1..N (alias: --web-domain)
  --model-domain HOST    Optional DNS domain for direct HTTPS vlm-gate gateway on Workspace-1 VM
  --allowed-cidr CIDR    CIDR allowed for SSH (default: auto-detect caller public IP /32)
  --model-api URL        (verify-local) OpenAI-compatible vlm-gate URL (default: http://172.16.62.253:8787/api/vlm/v1)
  --web-url URL          (verify-local) Live dashboard URL to probe (default: https://hackathon.naumann.cloud)
  --dry-run              Print planned commands & validate generated configs without mutating Azure
  -h, --help             Show this help
EOF
}

resolve_az() {
  if [ -n "${AZ_BIN:-}" ]; then
    printf '%s' "$AZ_BIN"
    return
  fi
  if command -v az >/dev/null 2>&1; then
    command -v az
  elif [ -x "$HOME/.local/bin/az" ]; then
    printf '%s' "$HOME/.local/bin/az"
  else
    die "Azure CLI ('az') not found. Install it: curl -sL https://aka.ms/InstallAzureCLIDeb | sudo bash"
  fi
}

resolve_hermes() {
  if [ -n "${HERMES_BIN:-}" ]; then
    printf '%s' "$HERMES_BIN"
    return
  fi
  if command -v hermes >/dev/null 2>&1; then
    command -v hermes
  elif [ -x "$HOME/.local/bin/hermes" ]; then
    printf '%s' "$HOME/.local/bin/hermes"
  elif [ -x "$HOME/workspace/vlm-cli-poc/.tools/hermes-venv/bin/hermes" ]; then
    printf '%s' "$HOME/workspace/vlm-cli-poc/.tools/hermes-venv/bin/hermes"
  else
    return 1
  fi
}

make_tmp_file() {
  mkdir -p "$SESSION_TMP_ROOT"
  chmod 700 "$(dirname "$SESSION_TMP_ROOT")" "$SESSION_TMP_ROOT"
  local f
  f="$(mktemp "$SESSION_TMP_ROOT/tmp.XXXXXXXXXX")"
  chmod 600 "$f"
  printf '%s' "$f"
}

make_tmp_dir() {
  mkdir -p "$SESSION_TMP_ROOT"
  chmod 700 "$(dirname "$SESSION_TMP_ROOT")" "$SESSION_TMP_ROOT"
  local d
  d="$(mktemp -d "$SESSION_TMP_ROOT/dir.XXXXXXXXXX")"
  chmod 700 "$d"
  printf '%s' "$d"
}

rand_hex() {
  local bytes="${1:-32}"
  python3 -c "import secrets; print(secrets.token_hex($bytes))"
}

detect_allowed_cidr() {
  if [ -n "$ALLOWED_CIDR" ]; then
    printf '%s' "$ALLOWED_CIDR"
    return
  fi
  if [ "$DRY_RUN" = "true" ]; then
    printf '%s' "203.0.113.10/32"
    return
  fi
  local ip=""
  ip="$(curl -fsS --max-time 4 https://api.ipify.org 2>/dev/null || true)"
  if [[ "$ip" =~ ^[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+$ ]]; then
    printf '%s/32' "$ip"
  else
    warn "Could not auto-detect public IP; pass --allowed-cidr <ip/32> to tighten SSH NSG."
    printf '%s' "0.0.0.0/0"
  fi
}

az_cmd() {
  local az
  az="$(resolve_az)"
  if [ "$DRY_RUN" = "true" ]; then
    printf '[dry-run] az' >&2
    local a
    for a in "$@"; do
      printf ' %q' "$a" >&2
    done
    printf '\n' >&2
    return 0
  fi
  "$az" "$@"
}

load_env_file() {
  local env_file="$STATE_DIR/azure.env"
  [ -f "$env_file" ] || die "Missing $env_file - run 'init-key' first."
  # shellcheck disable=SC1090
  set -a && source "$env_file" && set +a
  [ -n "${AZURE_TENANT_ID:-}" ] || die "AZURE_TENANT_ID missing in $env_file"
  [ -n "${AZURE_SUBSCRIPTION_ID:-}" ] || die "AZURE_SUBSCRIPTION_ID missing in $env_file"
  if [ "${AZURE_AUTH_MODE:-service-principal}" != "managed-identity" ]; then
    [ -n "${AZURE_CLIENT_ID:-}" ] || die "AZURE_CLIENT_ID missing in $env_file"
    [ -n "${AZURE_CLIENT_SECRET:-}" ] || die "AZURE_CLIENT_SECRET missing in $env_file"
  fi
  [ -n "${HACKATHON_LLM_API_KEY:-}" ] || die "HACKATHON_LLM_API_KEY missing in $env_file"
  [ -n "${SSH_KEY_PATH:-}" ] || die "SSH_KEY_PATH missing in $env_file"
  if [ -n "${AZURE_FOUNDRY_MODEL:-}" ] && [ "${MODEL_ID_EXPLICIT:-false}" != "true" ]; then
    MODEL_ID="$AZURE_FOUNDRY_MODEL"
  fi
  if [ -n "${AZURE_FOUNDRY_ENDPOINT:-}" ] && [ -z "${AZURE_FOUNDRY_MODELS:-}" ]; then
    AZURE_FOUNDRY_MODELS="$MODEL_ID"
  fi
  if [ -z "${WORKSPACE_AGENT_TOKEN:-}" ]; then
    WORKSPACE_AGENT_TOKEN="wsa-$(python3 -c 'import hashlib,sys; print(hashlib.sha256(sys.argv[1].encode()).hexdigest()[:40])' "$HACKATHON_LLM_API_KEY")"
    export WORKSPACE_AGENT_TOKEN
  fi
}

sp_login() {
  if [ "${AZURE_AUTH_MODE:-service-principal}" = "managed-identity" ]; then
    if [ "$DRY_RUN" = "true" ]; then
      log "[dry-run] az login --identity ${AZURE_MANAGED_IDENTITY_CLIENT_ID:+--client-id $AZURE_MANAGED_IDENTITY_CLIENT_ID}"
      return 0
    fi
    local az cur_sub=""
    az="$(resolve_az)"
    cur_sub="$("$az" account show --query id -o tsv 2>/dev/null || true)"
    if [ "$cur_sub" = "$AZURE_SUBSCRIPTION_ID" ]; then
      log "Using active Azure session for subscription $AZURE_SUBSCRIPTION_ID."
      return 0
    fi
    local cfg_dir
    cfg_dir="$(make_tmp_dir)"
    export AZURE_CONFIG_DIR="$cfg_dir"
    local id_args=()
    if [ -n "${AZURE_MANAGED_IDENTITY_CLIENT_ID:-}" ]; then
      id_args+=(--client-id "$AZURE_MANAGED_IDENTITY_CLIENT_ID")
    elif [ -n "${AZURE_MANAGED_IDENTITY_ID:-}" ]; then
      id_args+=(--username "$AZURE_MANAGED_IDENTITY_ID")
    fi
    "$az" login --identity ${id_args[@]+"${id_args[@]}"} --output none
    "$az" account set --subscription "$AZURE_SUBSCRIPTION_ID"
    log "Authenticated to Azure via Managed Identity (${AZURE_MANAGED_IDENTITY_CLIENT_ID:-system}) in isolated AZURE_CONFIG_DIR."
    return 0
  fi

  local cfg_dir
  cfg_dir="$(make_tmp_dir)"
  export AZURE_CONFIG_DIR="$cfg_dir"
  if [ "$DRY_RUN" = "true" ]; then
    log "[dry-run] az login --service-principal -u <AZURE_CLIENT_ID> -p <redacted> --tenant <AZURE_TENANT_ID> (isolated AZURE_CONFIG_DIR)"
    return 0
  fi
  local az
  az="$(resolve_az)"
  "$az" login --service-principal \
    --username "$AZURE_CLIENT_ID" \
    --password "$AZURE_CLIENT_SECRET" \
    --tenant "$AZURE_TENANT_ID" \
    --output none
  "$az" account set --subscription "$AZURE_SUBSCRIPTION_ID"
  log "Authenticated to Azure strictly via Service Principal ($AZURE_CLIENT_ID) in isolated AZURE_CONFIG_DIR."
}

demo_domain_for_index() {
  # Args: 1-based demo VM index
  local idx="$1"
  if [ -z "$DEMO_DOMAINS" ]; then
    printf ''
    return
  fi
  python3 - "$DEMO_DOMAINS" "$idx" <<'PY'
import sys
parts = [p.strip() for p in sys.argv[1].split(",") if p.strip()]
idx = int(sys.argv[2]) - 1
if 0 <= idx < len(parts):
    print(parts[idx])
elif len(parts) == 1 and idx == 0:
    print(parts[0])
else:
    print("")
PY
}

render_hermes_config() {
  local api_url="$1"
  local model_id="$2"
  local key_env="${3:-HACKATHON_LLM_API_KEY}"
  cat <<EOF
model:
  default: ${model_id}
  provider: vlm-gate
  context_length: 128000
providers:
  vlm-gate:
    name: Hackathon VLM Gate Cluster
    api: ${api_url}
    key_env: ${key_env}
    default_model: ${model_id}
    transport: chat_completions
    discover_models: false
toolsets:
- file
- terminal
agent:
  max_turns: 24
  environment_probe: false
compression:
  enabled: true
  threshold: 0.7
EOF
}

render_nginx_upstream() {
  # Args: 0 or more VLM machine private IPs (each serving vlm-gate node-bridge on :8787).
  # When AZURE_FOUNDRY_ENDPOINT or VLM_CLUSTER_URL is configured, Workspace-1's local hybrid VLM Gate bridge (:8788)
  # unifies Foundry + all Azure VLM GPU cluster nodes behind one model/host-aware router instead of blind round-robin.
  local servers=() ip
  if [ -n "${AZURE_FOUNDRY_ENDPOINT:-}" ] || [ -n "${VLM_CLUSTER_URL:-}" ]; then
    servers+=("127.0.0.1:${VLM_FOUNDRY_BRIDGE_PORT}")
  else
    for ip in "$@"; do
      [ -n "$ip" ] && servers+=("${ip}:${VLM_GATE_PORT}")
    done
  fi
  if [ "${#servers[@]}" -eq 0 ]; then
    cat <<EOF
server {
    listen 0.0.0.0:${VLM_GATE_PORT};
    server_name _;

    location / {
        default_type application/json;
        return 503 '{"error":"no VLM machines provisioned yet - run scripts/operator.sh h100-up or foundry-up"}\n';
    }
}
EOF
    return
  fi
  local srv
  printf 'upstream hackathon_vlm_gate_pool {\n'
  printf '    least_conn;\n'
  for srv in "${servers[@]}"; do
    printf '    server %s max_fails=2 fail_timeout=15s;\n' "$srv"
  done
  printf '}\n\n'
  cat <<EOF
server {
    listen 0.0.0.0:${VLM_GATE_PORT};
    server_name _;
    client_max_body_size 32m;

    location /_foundry/ {
        return 403;
    }

    location /_vlm_cluster/ {
        return 403;
    }

    location / {
        proxy_pass http://hackathon_vlm_gate_pool;
        proxy_http_version 1.1;
        proxy_set_header Connection "";
        proxy_set_header Host \$host;
        proxy_buffering off;
        proxy_read_timeout 600s;
        proxy_next_upstream error timeout http_502 http_503 http_504;
    }
}
EOF
}

render_foundry_gate_unit() {
  cat <<EOF
[Unit]
Description=Hackathon VLM Priority Gate for Azure AI Foundry (scripts/vlm_gate.py)
After=network-online.target

[Service]
User=${ADMIN_USER}
EnvironmentFile=/etc/hackathon/vlm-gate.env
ExecStart=/usr/bin/python3 -I /srv/hackathon/scripts/vlm_gate.py --listen-host 127.0.0.1 --listen-port ${VLM_RAW_GATE_PORT} --llama-upstream-host 127.0.0.1 --llama-upstream-port ${VLM_FOUNDRY_BRIDGE_PORT} --nvidia-smi "" --rung-timeout 90 --failed-switch-backoff 5
Restart=always
RestartSec=2

[Install]
WantedBy=multi-user.target
EOF
}

render_foundry_bridge_unit() {
  local f_name="${AZURE_FOUNDRY_NAME:-azure-ai-foundry}"
  cat <<EOF
[Unit]
Description=Hackathon VLM Gate Telemetry & Azure AI Foundry Bridge (${f_name})
After=hackathon-vlm-gate.service

[Service]
User=${ADMIN_USER}
WorkingDirectory=/srv/hackathon
EnvironmentFile=/etc/hackathon/vlm-gate.env
Environment=PATH=/home/${ADMIN_USER}/.local/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
ExecStart=/home/${ADMIN_USER}/.local/bin/uv run python -m hackathon.server.vlm_gate node-bridge --host 127.0.0.1 --port ${VLM_FOUNDRY_BRIDGE_PORT} --gate-url http://127.0.0.1:${VLM_RAW_GATE_PORT} --upstream-url http://127.0.0.1:${VLM_FOUNDRY_BRIDGE_PORT} --node-name ${f_name} --model ${MODEL_ID}
Restart=always
RestartSec=2

[Install]
WantedBy=multi-user.target
EOF
}

resolve_gpu_sku_profile() {
  # Prints "mod_flavor\tgpu_label\tvllm_extra_flags\tgpu_model_id"
  local sku="${1:-$H100_SKU}"
  local mod_flavor="server-open"
  local gpu_label="H100-80GB"
  local tp_size="1"
  local dtype_flag=""

  if [[ "$sku" == *NC*s_v3* && "$sku" != *T4* ]] || [[ "$sku" == *NC*s_v2* ]] || [[ "$sku" == *ND*s_v2* ]]; then
    # Volta V100 / Pascal P100 (CC <= 7.0) require proprietary -server- modules (NVIDIA -open- requires Turing+ CC >= 7.5)
    mod_flavor="server"
  fi

  case "$sku" in
    *NC6s_v3*)         gpu_label="V100-16GB";      tp_size="1"; dtype_flag="--dtype float16" ;;
    *NC12s_v3*)        gpu_label="2x-V100-32GB";   tp_size="2"; dtype_flag="--dtype float16" ;;
    *NC24*s_v3*)       gpu_label="4x-V100-64GB";   tp_size="4"; dtype_flag="--dtype float16" ;;
    *NC64as_T4*)       gpu_label="4x-T4-64GB";     tp_size="4"; dtype_flag="--dtype float16" ;;
    *T4*)              gpu_label="T4-16GB";        tp_size="1"; dtype_flag="--dtype float16" ;;
    *NC96ads_A100*)    gpu_label="4x-A100-320GB";  tp_size="4"; dtype_flag="--dtype bfloat16" ;;
    *NC48ads_A100*)    gpu_label="2x-A100-160GB";  tp_size="2"; dtype_flag="--dtype bfloat16" ;;
    *A100*)            gpu_label="A100-80GB";      tp_size="1"; dtype_flag="--dtype bfloat16" ;;
    *NV72ads_A10*)     gpu_label="2x-A10-48GB";    tp_size="2"; dtype_flag="--dtype bfloat16" ;;
    *A10*)             gpu_label="A10-24GB";       tp_size="1"; dtype_flag="--dtype bfloat16" ;;
    *H200*)            gpu_label="8x-H200-1128GB"; tp_size="8"; dtype_flag="" ;;
    *ND96isr_H100*)    gpu_label="8x-H100-640GB";  tp_size="8"; dtype_flag="" ;;
    *RTXPRO6000*)      gpu_label="RTX-PRO-6000-96GB"; tp_size="1"; dtype_flag="" ;;
    *NC80adis_H100*)   gpu_label="2x-H100-188GB";  tp_size="2"; dtype_flag="" ;;
    *NC40ads_H100*)    gpu_label="H100-94GB";      tp_size="1"; dtype_flag="" ;;
    *)                 gpu_label="H100-80GB";      tp_size="1"; dtype_flag="" ;;
  esac

  local extra_flags=""
  if [ "$tp_size" != "1" ]; then
    extra_flags="--tensor-parallel-size ${tp_size}"
  fi
  if [ -n "$dtype_flag" ]; then
    extra_flags="${extra_flags:+${extra_flags} }${dtype_flag}"
  fi

  local gpu_model="$MODEL_ID"
  if [ "${MODEL_ID_EXPLICIT:-false}" = "true" ]; then
    gpu_model="$MODEL_ID"
  elif [ -n "${VLM_GPU_MODEL:-}" ]; then
    gpu_model="$VLM_GPU_MODEL"
  elif [[ "$MODEL_ID" == */* ]]; then
    if [ "$dtype_flag" = "--dtype float16" ] && [[ "$MODEL_ID" == *-FP8* ]]; then
      gpu_model="Qwen/Qwen2.5-VL-7B-Instruct-AWQ"
    fi
  else
    if [ "$dtype_flag" = "--dtype float16" ]; then
      gpu_model="Qwen/Qwen2.5-VL-7B-Instruct-AWQ"
    else
      gpu_model="Qwen/Qwen2.5-VL-7B-Instruct"
    fi
  fi

  printf '%s|%s|%s|%s' "$mod_flavor" "$gpu_label" "$extra_flags" "$gpu_model"
}

render_h100_cloud_init() {
  local out_file="$1"
  local vm_label="${2:-vm-hackathon-h100-1}"
  local mod_flavor gpu_label vllm_extra_flags gpu_model_id eff_max_model_len
  IFS='|' read -r mod_flavor gpu_label vllm_extra_flags gpu_model_id <<<"$(resolve_gpu_sku_profile "$H100_SKU")"
  eff_max_model_len="$MAX_MODEL_LEN"
  if [[ "$gpu_model_id" == *Qwen3-* ]] && [ "${eff_max_model_len:-0}" -gt 40960 ]; then
    eff_max_model_len=40960
  fi
  cat >"$out_file" <<EOF
#!/usr/bin/env bash
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive

# Install NVIDIA (${mod_flavor}) driver + Docker + NVIDIA Container Toolkit + git/python3
if ! command -v nvidia-smi >/dev/null 2>&1; then
  KVER="\$(uname -r)"
  apt-get update -qq
  MOD_PKG="\$(apt-cache search "^linux-modules-nvidia-5[5-9][0-9]-${mod_flavor}-\${KVER}\$" | awk '{print \$1}' | sort -V | tail -n1)"
  if [ -z "\$MOD_PKG" ]; then
    MOD_PKG="\$(apt-cache search "^linux-modules-nvidia-[0-9]+-${mod_flavor}-\${KVER}\$" | awk '{print \$1}' | sort -V | tail -n1)"
  fi
  VER="\$(echo "\$MOD_PKG" | sed -E 's/^linux-modules-nvidia-([0-9]+)-${mod_flavor}-.*/\\1/')"
  apt-get install -y -qq git curl gnupg ca-certificates python3 python3-venv docker.io "\$MOD_PKG" "nvidia-utils-\${VER}-server" "libnvidia-compute-\${VER}-server"
  curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit.gpg
  curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
    | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit.gpg] https://#g' \
    > /etc/apt/sources.list.d/nvidia-container-toolkit.list
  apt-get update -qq && apt-get install -y -qq nvidia-container-toolkit
  nvidia-ctk runtime configure --runtime=docker
  modprobe nvidia || true
  modprobe nvidia_uvm || true
  systemctl enable --now docker
  systemctl restart docker
else
  apt-get update -qq
  apt-get install -y -qq git curl ca-certificates python3 python3-venv
fi

# Clone hackathon repo so scripts/vlm_gate.py and hackathon.server.vlm_gate node-bridge are available
mkdir -p /srv/hackathon /etc/hackathon
chown -R '${ADMIN_USER}:${ADMIN_USER}' /srv/hackathon
su - '${ADMIN_USER}' -c '
  set -euo pipefail
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="\$HOME/.local/bin:\$PATH"
  if [ ! -d /srv/hackathon/.git ]; then
    git clone --branch "${REPO_BRANCH}" "${REPO_URL}" /srv/hackathon
  fi
  cd /srv/hackathon && uv sync
'

# Run vLLM strictly on loopback 127.0.0.1:8000 (all VNet traffic enters via vlm-gate)
mkdir -p /var/cache/hackathon-hf
docker rm -f hackathon-vllm >/dev/null 2>&1 || true
docker run -d --name hackathon-vllm --restart unless-stopped \
  --shm-size=16g --gpus all \
  -p 127.0.0.1:8000:8000 \
  -v /var/cache/hackathon-hf:/root/.cache/huggingface \
  -e HUGGING_FACE_HUB_TOKEN='${HF_TOKEN}' \
  '${VLLM_IMAGE}' \
  '${gpu_model_id}' \
  --host 0.0.0.0 --port 8000 \
  --trust-remote-code \
  --enable-auto-tool-choice \
  --tool-call-parser hermes \
  --gpu-memory-utilization 0.92 \
  ${vllm_extra_flags:+${vllm_extra_flags} }--max-model-len '${eff_max_model_len}'

umask 077
cat >/etc/hackathon/vlm-gate.env <<'VLM_ENV_EOF'
VLM_GATE_TOKEN=${HACKATHON_LLM_API_KEY}
HACKATHON_LLM_API_KEY=${HACKATHON_LLM_API_KEY}
VLM_ENV_EOF
chown '${ADMIN_USER}:${ADMIN_USER}' /etc/hackathon/vlm-gate.env
chmod 600 /etc/hackathon/vlm-gate.env

cat >/etc/systemd/system/hackathon-vlm-gate.service <<'UNIT_GATE_EOF'
[Unit]
Description=Hackathon VLM Priority Gate (scripts/vlm_gate.py)
After=network-online.target docker.service

[Service]
User=${ADMIN_USER}
EnvironmentFile=/etc/hackathon/vlm-gate.env
ExecStart=/usr/bin/python3 -I /srv/hackathon/scripts/vlm_gate.py --listen-host 0.0.0.0 --listen-port ${VLM_RAW_GATE_PORT} --llama-upstream-host 127.0.0.1 --llama-upstream-port 8000 --nvidia-smi "" --rung-timeout 90 --failed-switch-backoff 5
Restart=always
RestartSec=2

[Install]
WantedBy=multi-user.target
UNIT_GATE_EOF

cat >/etc/systemd/system/hackathon-vlm-bridge.service <<'UNIT_BRIDGE_EOF'
[Unit]
Description=Hackathon VLM Gate Telemetry & OpenAI /api/vlm/* Bridge
After=hackathon-vlm-gate.service

[Service]
User=${ADMIN_USER}
WorkingDirectory=/srv/hackathon
EnvironmentFile=/etc/hackathon/vlm-gate.env
Environment=PATH=/home/${ADMIN_USER}/.local/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
ExecStart=/home/${ADMIN_USER}/.local/bin/uv run python -m hackathon.server.vlm_gate node-bridge --host 0.0.0.0 --port ${VLM_GATE_PORT} --gate-url http://127.0.0.1:${VLM_RAW_GATE_PORT} --upstream-url http://127.0.0.1:8000 --node-name ${vm_label} --gpu-label ${gpu_label} --model ${gpu_model_id}
Restart=always
RestartSec=2

[Install]
WantedBy=multi-user.target
UNIT_BRIDGE_EOF

systemctl daemon-reload
systemctl enable --now hackathon-vlm-gate.service hackathon-vlm-bridge.service
EOF
}

render_workspace_cloud_init() {
  local out_file="$1"
  local ws_idx="$2"
  local ws1_priv_ip="$3"
  local enable_agent_service="$4"
  shift 4
  local h100_ips=("$@")

  local gate_api_url="http://127.0.0.1:${VLM_GATE_PORT}/api/vlm/v1"
  if [ "$ws_idx" != "1" ] && [ -n "$ws1_priv_ip" ]; then
    gate_api_url="http://${ws1_priv_ip}:${VLM_GATE_PORT}/api/vlm/v1"
  fi
  local nginx_conf hermes_cfg
  nginx_conf="$(render_nginx_upstream ${h100_ips[@]+"${h100_ips[@]}"})"
  hermes_cfg="$(render_hermes_config "$gate_api_url" "$MODEL_ID" "HACKATHON_LLM_API_KEY")"

  cat >"$out_file" <<EOF
#!/usr/bin/env bash
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive

apt-get update -qq
apt-get install -y -qq git curl jq ca-certificates tmux python3 python3-venv
EOF

  if [ "$ws_idx" = "1" ]; then
    cat >>"$out_file" <<EOF
apt-get install -y -qq nginx

# Install Azure CLI on primary Workspace-1 VM so scripts/operator.sh manages the fleet
if ! command -v az >/dev/null 2>&1; then
  curl -sL https://aka.ms/InstallAzureCLIDeb | bash
fi

# Configure nginx VLM Gate load-balancing proxy across VLM GPU nodes on private VNet
rm -f /etc/nginx/sites-enabled/default
cat >/etc/nginx/conf.d/hackathon-vllm.conf <<'NGINX_EOF'
${nginx_conf}
NGINX_EOF
chown '${ADMIN_USER}:${ADMIN_USER}' /etc/nginx/conf.d/hackathon-vllm.conf
cat >/etc/sudoers.d/hackathon-nginx <<'SUDO_EOF'
${ADMIN_USER} ALL=(root) NOPASSWD: /usr/sbin/nginx -t, /usr/bin/systemctl reload nginx
SUDO_EOF
chmod 440 /etc/sudoers.d/hackathon-nginx
visudo -cf /etc/sudoers.d/hackathon-nginx
nginx -t
systemctl enable --now nginx
systemctl reload nginx

if [ -n '${MODEL_DOMAIN}' ]; then
  apt-get install -y -qq debian-keyring debian-archive-keyring apt-transport-https
  curl -1sLf 'https://dl.cloudsmith.io/public/caddy/stable/gpg.key' | gpg --dearmor -o /usr/share/keyrings/caddy-stable-archive-keyring.gpg
  curl -1sLf 'https://dl.cloudsmith.io/public/caddy/stable/debian.deb.txt' > /etc/apt/sources.list.d/caddy-stable.list
  apt-get update -qq && apt-get install -y -qq caddy
  cat >/etc/caddy/Caddyfile <<CADDY_EOF
${MODEL_DOMAIN} {
    reverse_proxy 127.0.0.1:${VLM_GATE_PORT} {
        flush_interval -1
    }
}
CADDY_EOF
  systemctl enable --now caddy
  systemctl reload caddy
fi
EOF
  fi

  cat >>"$out_file" <<EOF

# Provision GitHub repository + Hermes CLI wired to VLM Gate on every Workspace VM
mkdir -p /srv/hackathon /etc/hackathon
chown -R '${ADMIN_USER}:${ADMIN_USER}' /srv/hackathon
su - '${ADMIN_USER}' -c '
  set -euo pipefail
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="\$HOME/.local/bin:\$PATH"
  if [ ! -d /srv/hackathon/.git ]; then
    git clone --branch "${REPO_BRANCH}" "${REPO_URL}" /srv/hackathon
  fi
  cd /srv/hackathon && uv sync
  uv tool install --python 3.12 hermes-agent
'

install -d -m 700 -o '${ADMIN_USER}' -g '${ADMIN_USER}' "/home/${ADMIN_USER}/.hermes"
cat >"/home/${ADMIN_USER}/.hermes/config.yaml" <<'HERMES_EOF'
${hermes_cfg}
HERMES_EOF
cat >"/home/${ADMIN_USER}/.hermes/.env" <<'ENV_EOF'
HACKATHON_LLM_API_KEY=${HACKATHON_LLM_API_KEY}
ENV_EOF
chown '${ADMIN_USER}:${ADMIN_USER}' "/home/${ADMIN_USER}/.hermes/config.yaml" "/home/${ADMIN_USER}/.hermes/.env"
chmod 600 "/home/${ADMIN_USER}/.hermes/config.yaml" "/home/${ADMIN_USER}/.hermes/.env"
EOF

  if [ "$ws_idx" = "1" ] && { [ -n "${AZURE_FOUNDRY_ENDPOINT:-}" ] || [ -n "${VLM_CLUSTER_URL:-}" ]; }; then
    local fg_unit fb_unit
    fg_unit="$(render_foundry_gate_unit)"
    fb_unit="$(render_foundry_bridge_unit)"
    cat >>"$out_file" <<EOF

# Workspace-1 Hybrid Azure AI Foundry + VLM Cluster Gate (scripts/vlm_gate.py :${VLM_RAW_GATE_PORT} -> node-bridge :${VLM_FOUNDRY_BRIDGE_PORT} -> nginx :${VLM_GATE_PORT})
umask 077
cat >/etc/hackathon/vlm-gate.env <<'FOUNDRY_ENV_EOF'
VLM_GATE_TOKEN=${HACKATHON_LLM_API_KEY}
HACKATHON_LLM_API_KEY=${HACKATHON_LLM_API_KEY}
AZURE_AUTH_MODE=${AZURE_AUTH_MODE:-managed-identity}
AZURE_MANAGED_IDENTITY_CLIENT_ID=${AZURE_MANAGED_IDENTITY_CLIENT_ID:-}
AZURE_LOCATION=${AZURE_LOCATION}
AZURE_FOUNDRY_NAME=${AZURE_FOUNDRY_NAME:-azure-ai-foundry}
AZURE_FOUNDRY_ENDPOINT=${AZURE_FOUNDRY_ENDPOINT:-}
AZURE_FOUNDRY_MODEL=${MODEL_ID}
AZURE_FOUNDRY_MODELS=${AZURE_FOUNDRY_MODELS:-${MODEL_ID}}
VLM_CLUSTER_URL=${VLM_CLUSTER_URL:-}
FOUNDRY_ENV_EOF
chown '${ADMIN_USER}:${ADMIN_USER}' /etc/hackathon/vlm-gate.env
chmod 600 /etc/hackathon/vlm-gate.env

cat >/etc/systemd/system/hackathon-vlm-gate.service <<'FOUNDRY_GATE_EOF'
${fg_unit}
FOUNDRY_GATE_EOF

cat >/etc/systemd/system/hackathon-vlm-bridge.service <<'FOUNDRY_BRIDGE_EOF'
${fb_unit}
FOUNDRY_BRIDGE_EOF

systemctl daemon-reload
systemctl enable --now hackathon-vlm-gate.service hackathon-vlm-bridge.service
EOF
  fi

  if [ "$enable_agent_service" = "true" ]; then
    cat >>"$out_file" <<EOF

# Dedicated 3rd Workspace Machine: run authenticated Hermes Workspace Agent service for Demo VMs
umask 077
cat >/etc/hackathon/workspace-agent.env <<'WSA_ENV_EOF'
WORKSPACE_AGENT_TOKEN=${WORKSPACE_AGENT_TOKEN}
HACKATHON_LLM_API_KEY=${HACKATHON_LLM_API_KEY}
VLM_API_BASE=${gate_api_url}
HERMES_HOME=/home/${ADMIN_USER}/.hermes
WSA_ENV_EOF
chown '${ADMIN_USER}:${ADMIN_USER}' /etc/hackathon/workspace-agent.env
chmod 600 /etc/hackathon/workspace-agent.env

cat >/etc/systemd/system/hackathon-workspace-agent.service <<UNIT_WSA_EOF
[Unit]
Description=Hackathon Hermes Workspace Agent Service (Workspace ${ws_idx})
After=network-online.target

[Service]
User=${ADMIN_USER}
WorkingDirectory=/srv/hackathon
EnvironmentFile=/etc/hackathon/workspace-agent.env
Environment=PATH=/home/${ADMIN_USER}/.local/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
ExecStart=/home/${ADMIN_USER}/.local/bin/uv run python -m hackathon.server.vlm_gate workspace-agent --workspace /srv/hackathon --host 0.0.0.0 --port ${WORKSPACE_AGENT_PORT} --provider vlm-gate --model ${MODEL_ID}
Restart=always
RestartSec=2

[Install]
WantedBy=multi-user.target
UNIT_WSA_EOF
systemctl daemon-reload
systemctl enable --now hackathon-workspace-agent.service
EOF
  fi
}

render_demo_cloud_init() {
  local out_file="$1"
  local domain="$2"
  local ws1_priv_ip="${3:-}"
  local ws3_priv_ip="${4:-}"
  local site_addr="${domain:-:80}"
  local vlm_upstream=""
  local wsa_upstream=""
  [ -n "$ws1_priv_ip" ] && vlm_upstream="http://${ws1_priv_ip}:${VLM_GATE_PORT}"
  [ -n "$ws3_priv_ip" ] && wsa_upstream="http://${ws3_priv_ip}:${WORKSPACE_AGENT_PORT}"

  cat >"$out_file" <<EOF
#!/usr/bin/env bash
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive

apt-get update -qq
apt-get install -y -qq git curl ca-certificates gnupg
install -m 0755 -d /etc/apt/keyrings
curl -fsSL https://download.docker.com/linux/ubuntu/gpg | gpg --dearmor -o /etc/apt/keyrings/docker.gpg
chmod a+r /etc/apt/keyrings/docker.gpg
echo "deb [arch=\$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.gpg] https://download.docker.com/linux/ubuntu \$(. /etc/os-release && echo "\$VERSION_CODENAME") stable" \
  > /etc/apt/sources.list.d/docker.list
apt-get update -qq
apt-get install -y -qq docker-ce docker-ce-cli containerd.io docker-compose-plugin
systemctl enable --now docker
usermod -aG docker '${ADMIN_USER}' || true

mkdir -p /srv/hackathon /etc/hackathon
chown -R '${ADMIN_USER}:${ADMIN_USER}' /srv/hackathon

if [ ! -f /etc/hackathon/demo.env ]; then
  umask 077
  cat >/etc/hackathon/demo.env <<ENV_EOF
POSTGRES_DB=hackathon
POSTGRES_USER=hackathon
POSTGRES_PASSWORD=\$(python3 -c 'import secrets; print(secrets.token_hex(24))')
FLOWABLE_USER=rest-admin
FLOWABLE_PASSWORD=\$(python3 -c 'import secrets; print(secrets.token_hex(24))')
INGEST_TOKEN=\$(python3 -c 'import secrets; print(secrets.token_hex(24))')
INTERNAL_BPMN_TOKEN=\$(python3 -c 'import secrets; print(secrets.token_hex(24))')
ADMIN_TOKEN=\$(python3 -c 'import secrets; print(secrets.token_hex(24))')
INSPECTOR_DEV_PASSWORD=\$(python3 -c 'import secrets; print(secrets.token_hex(16))')
DEMO_GENERATOR_ENABLED=true
WEB_SITE_ADDRESS=${site_addr}
VLM_UPSTREAM_URL=${vlm_upstream}
VLM_API_KEY=${HACKATHON_LLM_API_KEY}
WORKSPACE_AGENT_URL=${wsa_upstream}
WORKSPACE_AGENT_TOKEN=${WORKSPACE_AGENT_TOKEN:-}
ENV_EOF
  chown '${ADMIN_USER}:${ADMIN_USER}' /etc/hackathon/demo.env
  chmod 600 /etc/hackathon/demo.env
fi

su - '${ADMIN_USER}' -c '
  set -euo pipefail
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="\$HOME/.local/bin:\$PATH"
  if [ ! -d /srv/hackathon/.git ]; then
    git clone --branch "${REPO_BRANCH}" "${REPO_URL}" /srv/hackathon
  fi
  cd /srv/hackathon
  uv sync
  uv run python scripts/build_site.py
'

cd /srv/hackathon
docker compose \
  -f docker/docker-compose.dashboard.yml \
  -f docker/docker-compose.standalone.yml \
  --env-file /etc/hackathon/demo.env \
  up -d --build
EOF
}

ensure_network() {
  local cidr="$1"
  log "Ensuring VNet ($VNET_NAME) and tight NSGs (SSH allowed from $cidr; VLM gate & workspace agent VNet-only)..."
  if [ "$DRY_RUN" != "true" ] && "$(resolve_az)" network vnet show --resource-group "$AZURE_RESOURCE_GROUP" --name "$VNET_NAME" --output none >/dev/null 2>&1; then
    az_cmd network vnet subnet create \
      --resource-group "$AZURE_RESOURCE_GROUP" \
      --vnet-name "$VNET_NAME" \
      --name "$SUBNET_NAME" \
      --address-prefixes 10.42.1.0/24 \
      --output none
  else
    az_cmd network vnet create \
      --resource-group "$AZURE_RESOURCE_GROUP" \
      --name "$VNET_NAME" \
      --location "$AZURE_LOCATION" \
      --address-prefixes 10.42.0.0/16 \
      --subnet-name "$SUBNET_NAME" \
      --subnet-prefixes 10.42.1.0/24 \
      --output none
  fi

  # Attach Standard NAT Gateway so private GPU VMs (--public-ip-address "") have outbound SNAT on Azure
  az_cmd network public-ip create \
    --resource-group "$AZURE_RESOURCE_GROUP" \
    --name pip-nat-hackathon \
    --location "$AZURE_LOCATION" \
    --sku Standard \
    --allocation-method Static \
    --output none
  az_cmd network nat gateway create \
    --resource-group "$AZURE_RESOURCE_GROUP" \
    --name nat-hackathon \
    --location "$AZURE_LOCATION" \
    --public-ip-addresses pip-nat-hackathon \
    --idle-timeout 10 \
    --output none
  az_cmd network vnet subnet update \
    --resource-group "$AZURE_RESOURCE_GROUP" \
    --vnet-name "$VNET_NAME" \
    --name "$SUBNET_NAME" \
    --nat-gateway nat-hackathon \
    --output none

  az_cmd network nsg create --resource-group "$AZURE_RESOURCE_GROUP" --name nsg-workspace --location "$AZURE_LOCATION" --output none
  az_cmd network nsg rule create --resource-group "$AZURE_RESOURCE_GROUP" --nsg-name nsg-workspace \
    --name allow-ssh-vnet --priority 100 --direction Inbound --access Allow --protocol Tcp \
    --source-address-prefixes VirtualNetwork --destination-port-ranges 22 --output none
  if [ -n "$cidr" ] && [ "$cidr" != "VirtualNetwork" ]; then
    az_cmd network nsg rule create --resource-group "$AZURE_RESOURCE_GROUP" --nsg-name nsg-workspace \
      --name allow-ssh --priority 105 --direction Inbound --access Allow --protocol Tcp \
      --source-address-prefixes "$cidr" --destination-port-ranges 22 --output none
  fi
  if [ -n "$MODEL_DOMAIN" ]; then
    az_cmd network nsg rule create --resource-group "$AZURE_RESOURCE_GROUP" --nsg-name nsg-workspace \
      --name allow-https-gateway --priority 110 --direction Inbound --access Allow --protocol Tcp \
      --source-address-prefixes Internet --destination-port-ranges 80 443 --output none
  fi
  az_cmd network nsg rule create --resource-group "$AZURE_RESOURCE_GROUP" --nsg-name nsg-workspace \
    --name allow-vlm-agent-vnet --priority 120 --direction Inbound --access Allow --protocol Tcp \
    --source-address-prefixes VirtualNetwork --destination-port-ranges "$VLM_GATE_PORT" "$WORKSPACE_AGENT_PORT" --output none
  az_cmd network nsg rule create --resource-group "$AZURE_RESOURCE_GROUP" --nsg-name nsg-workspace \
    --name deny-vlm-agent-internet --priority 200 --direction Inbound --access Deny --protocol Tcp \
    --source-address-prefixes Internet --destination-port-ranges "$VLM_GATE_PORT" "$WORKSPACE_AGENT_PORT" --output none

  az_cmd network nsg create --resource-group "$AZURE_RESOURCE_GROUP" --name nsg-h100 --location "$AZURE_LOCATION" --output none
  az_cmd network nsg rule create --resource-group "$AZURE_RESOURCE_GROUP" --nsg-name nsg-h100 \
    --name allow-ssh-vnet --priority 100 --direction Inbound --access Allow --protocol Tcp \
    --source-address-prefixes VirtualNetwork --destination-port-ranges 22 --output none
  if [ -n "$cidr" ] && [ "$cidr" != "VirtualNetwork" ]; then
    az_cmd network nsg rule create --resource-group "$AZURE_RESOURCE_GROUP" --nsg-name nsg-h100 \
      --name allow-ssh --priority 105 --direction Inbound --access Allow --protocol Tcp \
      --source-address-prefixes "$cidr" --destination-port-ranges 22 --output none
  fi
  az_cmd network nsg rule create --resource-group "$AZURE_RESOURCE_GROUP" --nsg-name nsg-h100 \
    --name allow-vlm-vnet --priority 110 --direction Inbound --access Allow --protocol Tcp \
    --source-address-prefixes VirtualNetwork --destination-port-ranges "$VLM_GATE_PORT" "$VLM_RAW_GATE_PORT" --output none
  az_cmd network nsg rule create --resource-group "$AZURE_RESOURCE_GROUP" --nsg-name nsg-h100 \
    --name deny-vllm-internet --priority 200 --direction Inbound --access Deny --protocol Tcp \
    --source-address-prefixes Internet --destination-port-ranges 8000 "$VLM_GATE_PORT" "$VLM_RAW_GATE_PORT" --output none
}

ensure_web_nsg() {
  local cidr="$1"
  az_cmd network nsg create --resource-group "$AZURE_RESOURCE_GROUP" --name nsg-web --location "$AZURE_LOCATION" --output none
  az_cmd network nsg rule create --resource-group "$AZURE_RESOURCE_GROUP" --nsg-name nsg-web \
    --name allow-ssh-vnet --priority 100 --direction Inbound --access Allow --protocol Tcp \
    --source-address-prefixes VirtualNetwork --destination-port-ranges 22 --output none
  if [ -n "$cidr" ] && [ "$cidr" != "VirtualNetwork" ]; then
    az_cmd network nsg rule create --resource-group "$AZURE_RESOURCE_GROUP" --nsg-name nsg-web \
      --name allow-ssh --priority 105 --direction Inbound --access Allow --protocol Tcp \
      --source-address-prefixes "$cidr" --destination-port-ranges 22 --output none
  fi
  az_cmd network nsg rule create --resource-group "$AZURE_RESOURCE_GROUP" --nsg-name nsg-web \
    --name allow-http-https --priority 110 --direction Inbound --access Allow --protocol Tcp \
    --source-address-prefixes Internet --destination-port-ranges 80 443 --output none
}

effective_gpu_location() {
  printf '%s' "${GPU_LOCATION:-$AZURE_LOCATION}"
}

gpu_region_octet() {
  local loc="${1:-$(effective_gpu_location)}"
  if [ "$loc" = "$AZURE_LOCATION" ]; then
    printf '42'
    return
  fi
  case "$loc" in
    centralus)        printf '43' ;;
    eastus2)          printf '44' ;;
    eastus)           printf '45' ;;
    southcentralus)   printf '46' ;;
    westus3)          printf '47' ;;
    swedencentral)    printf '48' ;;
    westeurope)       printf '49' ;;
    northeurope)      printf '50' ;;
    *) python3 -c 'import hashlib,sys; print(51 + (int(hashlib.sha256(sys.argv[1].encode()).hexdigest()[:8], 16) % 150))' "$loc" ;;
  esac
}

ensure_gpu_region_network() {
  # When GPU_LOCATION differs from AZURE_LOCATION (e.g. centralus or eastus2 H100/H200 peered into switzerlandnorth),
  # create regional VNet + Standard NAT Gateway + private NSG and establish two-way Global VNet Peering.
  local gloc
  gloc="$(effective_gpu_location)"
  if [ "$gloc" = "$AZURE_LOCATION" ]; then
    return 0
  fi
  local oct vnet_g="vnet-hackathon-${gloc}" nsg_g="nsg-h100-${gloc}" pip_g="pip-nat-hackathon-${gloc}" nat_g="nat-hackathon-${gloc}"
  oct="$(gpu_region_octet "$gloc")"
  log "Ensuring peered GPU VNet ($vnet_g 10.${oct}.0.0/16 in $gloc <-> $VNET_NAME in $AZURE_LOCATION)..."

  if [ "$DRY_RUN" != "true" ] && "$(resolve_az)" network vnet show --resource-group "$AZURE_RESOURCE_GROUP" --name "$vnet_g" --output none >/dev/null 2>&1; then
    az_cmd network vnet subnet create \
      --resource-group "$AZURE_RESOURCE_GROUP" \
      --vnet-name "$vnet_g" \
      --name "$SUBNET_NAME" \
      --address-prefixes "10.${oct}.1.0/24" \
      --output none
  else
    az_cmd network vnet create \
      --resource-group "$AZURE_RESOURCE_GROUP" \
      --name "$vnet_g" \
      --location "$gloc" \
      --address-prefixes "10.${oct}.0.0/16" \
      --subnet-name "$SUBNET_NAME" \
      --subnet-prefixes "10.${oct}.1.0/24" \
      --output none
  fi

  az_cmd network public-ip create \
    --resource-group "$AZURE_RESOURCE_GROUP" \
    --name "$pip_g" \
    --location "$gloc" \
    --sku Standard \
    --allocation-method Static \
    --output none
  az_cmd network nat gateway create \
    --resource-group "$AZURE_RESOURCE_GROUP" \
    --name "$nat_g" \
    --location "$gloc" \
    --public-ip-addresses "$pip_g" \
    --idle-timeout 10 \
    --output none
  az_cmd network vnet subnet update \
    --resource-group "$AZURE_RESOURCE_GROUP" \
    --vnet-name "$vnet_g" \
    --name "$SUBNET_NAME" \
    --nat-gateway "$nat_g" \
    --output none

  az_cmd network nsg create --resource-group "$AZURE_RESOURCE_GROUP" --name "$nsg_g" --location "$gloc" --output none
  az_cmd network nsg rule create --resource-group "$AZURE_RESOURCE_GROUP" --nsg-name "$nsg_g" \
    --name allow-ssh-vnet --priority 100 --direction Inbound --access Allow --protocol Tcp \
    --source-address-prefixes VirtualNetwork --destination-port-ranges 22 --output none
  az_cmd network nsg rule create --resource-group "$AZURE_RESOURCE_GROUP" --nsg-name "$nsg_g" \
    --name allow-vlm-vnet --priority 110 --direction Inbound --access Allow --protocol Tcp \
    --source-address-prefixes VirtualNetwork --destination-port-ranges "$VLM_GATE_PORT" "$VLM_RAW_GATE_PORT" --output none
  az_cmd network nsg rule create --resource-group "$AZURE_RESOURCE_GROUP" --nsg-name "$nsg_g" \
    --name deny-vllm-internet --priority 200 --direction Inbound --access Deny --protocol Tcp \
    --source-address-prefixes Internet --destination-port-ranges 8000 "$VLM_GATE_PORT" "$VLM_RAW_GATE_PORT" --output none

  local primary_id="/subscriptions/${AZURE_SUBSCRIPTION_ID}/resourceGroups/${AZURE_RESOURCE_GROUP}/providers/Microsoft.Network/virtualNetworks/${VNET_NAME}"
  local regional_id="/subscriptions/${AZURE_SUBSCRIPTION_ID}/resourceGroups/${AZURE_RESOURCE_GROUP}/providers/Microsoft.Network/virtualNetworks/${vnet_g}"
  az_cmd network vnet peering create \
    --resource-group "$AZURE_RESOURCE_GROUP" \
    --name "peer-to-${gloc}" \
    --vnet-name "$VNET_NAME" \
    --remote-vnet "$regional_id" \
    --allow-vnet-access \
    --output none
  az_cmd network vnet peering create \
    --resource-group "$AZURE_RESOURCE_GROUP" \
    --name "peer-to-primary" \
    --vnet-name "$vnet_g" \
    --remote-vnet "$primary_id" \
    --allow-vnet-access \
    --output none
}

create_h100_vm() {
  local idx="$1"
  local gloc vm_name vnet_use nsg_use oct
  gloc="$(effective_gpu_location)"
  oct="$(gpu_region_octet "$gloc")"
  if [ "$gloc" = "$AZURE_LOCATION" ]; then
    vm_name="vm-hackathon-h100-${idx}"
    vnet_use="$VNET_NAME"
    nsg_use="nsg-h100"
  else
    vm_name="vm-hackathon-h100-${gloc}-${idx}"
    vnet_use="vnet-hackathon-${gloc}"
    nsg_use="nsg-h100-${gloc}"
  fi
  local ci_file
  ci_file="$(make_tmp_file)"
  render_h100_cloud_init "$ci_file" "$vm_name"

  local vm_img="$VM_IMAGE"
  local extra_args=()
  if [ "$H100_SPOT" = "true" ]; then
    extra_args+=(--priority Spot --eviction-policy Deallocate --max-price -1)
  fi
  if [[ "$H100_SKU" == *NCC* ]]; then
    extra_args+=(--security-type ConfidentialVM --os-disk-security-encryption-type VMGuestStateOnly --enable-vtpm true --enable-secure-boot true)
    if [ "$vm_img" = "Canonical:ubuntu-24_04-lts:server:latest" ]; then
      vm_img="Canonical:ubuntu-24_04-lts:cvm:latest"
    fi
  fi

  log "Creating VLM GPU VM $vm_name ($H100_SKU in $gloc, image=$vm_img, model=$MODEL_ID, vlm-gate=:${VLM_GATE_PORT}, spot=$H100_SPOT)..."
  az_cmd vm create \
    --resource-group "$AZURE_RESOURCE_GROUP" \
    --name "$vm_name" \
    --location "$gloc" \
    --size "$H100_SKU" \
    --image "$vm_img" \
    --admin-username "$ADMIN_USER" \
    --ssh-key-values "${SSH_KEY_PATH}.pub" \
    --vnet-name "$vnet_use" \
    --subnet "$SUBNET_NAME" \
    --nsg "$nsg_use" \
    --public-ip-address "" \
    --os-disk-size-gb 256 \
    --custom-data "${ci_file}" \
    --tags role=h100 "gpu_region=${gloc}" project=hackathon \
    "${extra_args[@]}" \
    --output none || die "Failed to create or allocate $vm_name ($H100_SKU in $gloc)"

  if [ "$DRY_RUN" = "true" ]; then
    printf '10.%s.1.%d' "$oct" "$((9 + idx))"
    return
  fi
  local az ip
  az="$(resolve_az)"
  ip="$("$az" vm list-ip-addresses --resource-group "$AZURE_RESOURCE_GROUP" --name "$vm_name" \
    --query '[0].virtualMachine.network.privateIpAddresses[0]' -o tsv)"
  [ -n "$ip" ] || die "Failed to read private IP of $vm_name"
  printf '%s' "$ip"
}

create_workspace_vm_indexed() {
  # Prints "<public_ip>\t<private_ip>"
  local idx="$1"
  local ws1_priv_ip="$2"
  local enable_agent="$3"
  shift 3
  local h100_ips=("$@")
  local vm_name="vm-hackathon-workspace-${idx}"
  local role_tag="workspace"
  [ "$enable_agent" = "true" ] && role_tag="workspace-agent"

  local ci_file
  ci_file="$(make_tmp_file)"
  render_workspace_cloud_init "$ci_file" "$idx" "$ws1_priv_ip" "$enable_agent" ${h100_ips[@]+"${h100_ips[@]}"}

  local id_args=()
  if [ "$idx" = "1" ] && [ -n "${AZURE_MANAGED_IDENTITY_ID:-}" ]; then
    id_args+=(--assign-identity "$AZURE_MANAGED_IDENTITY_ID")
  fi

  log "Creating Workspace VM $vm_name ($WORKSPACE_SKU, role=$role_tag)..."
  az_cmd vm create \
    --resource-group "$AZURE_RESOURCE_GROUP" \
    --name "$vm_name" \
    --location "$AZURE_LOCATION" \
    --size "$WORKSPACE_SKU" \
    --image "$VM_IMAGE" \
    --admin-username "$ADMIN_USER" \
    --ssh-key-values "${SSH_KEY_PATH}.pub" \
    --vnet-name "$VNET_NAME" \
    --subnet "$SUBNET_NAME" \
    --nsg nsg-workspace \
    --public-ip-sku Standard \
    --os-disk-size-gb 128 \
    --custom-data "${ci_file}" \
    --tags "role=${role_tag}" "workspace_index=${idx}" project=hackathon \
    ${id_args[@]+"${id_args[@]}"} \
    --output none

  if [ "$DRY_RUN" = "true" ]; then
    printf '20.0.0.%d\t10.42.1.%d' "$((9 + idx))" "$((20 + idx))"
    return
  fi
  local az pub priv
  az="$(resolve_az)"
  pub="$("$az" vm list-ip-addresses --resource-group "$AZURE_RESOURCE_GROUP" --name "$vm_name" \
    --query '[0].virtualMachine.network.publicIpAddresses[0].ipAddress' -o tsv)"
  priv="$("$az" vm list-ip-addresses --resource-group "$AZURE_RESOURCE_GROUP" --name "$vm_name" \
    --query '[0].virtualMachine.network.privateIpAddresses[0]' -o tsv)"
  [ -n "$pub" ] && [ -n "$priv" ] || die "Failed to read IPs of $vm_name"
  printf '%s\t%s' "$pub" "$priv"
}

create_workspace_fleet() {
  # Creates WORKSPACE_COUNT workspace VMs (1..N). #1 is primary operator + VLM gate pool; #3 (or last if >=3) is Hermes agent workspace.
  # Populates globals CREATED_WS_LINES ("name\trole\tpub\tpriv"), CREATED_WS1_PUB, CREATED_WS1_PRIV, CREATED_WS3_PRIV.
  local h100_ips=("$@")
  CREATED_WS_LINES=()
  CREATED_WS1_PUB=""
  CREATED_WS1_PRIV=""
  CREATED_WS3_PRIV=""

  local i is_agent out pub priv role
  for ((i = 1; i <= WORKSPACE_COUNT; i++)); do
    is_agent="false"
    if [ "$i" -eq 3 ] || { [ "$WORKSPACE_COUNT" -lt 3 ] && [ "$i" -eq "$WORKSPACE_COUNT" ] && [ "$WORKSPACE_COUNT" -ge 2 ]; }; then
      is_agent="true"
    fi
    out="$(create_workspace_vm_indexed "$i" "$CREATED_WS1_PRIV" "$is_agent" ${h100_ips[@]+"${h100_ips[@]}"})"
    pub="${out%%$'\t'*}"
    priv="${out#*$'\t'}"
    role="workspace"
    [ "$is_agent" = "true" ] && role="workspace-agent"
    if [ "$i" -eq 1 ]; then
      CREATED_WS1_PUB="$pub"
      CREATED_WS1_PRIV="$priv"
    fi
    if [ "$is_agent" = "true" ]; then
      CREATED_WS3_PRIV="$priv"
    fi
    CREATED_WS_LINES+=("vm-hackathon-workspace-${i}"$'\t'"${role}"$'\t'"${pub}"$'\t'"${priv}")
  done
  if [ -z "$CREATED_WS3_PRIV" ]; then
    CREATED_WS3_PRIV="$CREATED_WS1_PRIV"
  fi
}

create_demo_vm_indexed() {
  # Prints "<public_ip>\t<private_ip>\t<url>"
  local idx="$1"
  local cidr="$2"
  local ws1_priv="${3:-}"
  local ws3_priv="${4:-}"
  local vm_name="vm-hackathon-demo-${idx}"
  local dom
  dom="$(demo_domain_for_index "$idx")"

  local ci_file
  ci_file="$(make_tmp_file)"
  render_demo_cloud_init "$ci_file" "$dom" "$ws1_priv" "$ws3_priv"

  log "Creating Page-Serving Demo VM $vm_name ($DEMO_SKU, domain=${dom:-<ip-http>})..."
  az_cmd vm create \
    --resource-group "$AZURE_RESOURCE_GROUP" \
    --name "$vm_name" \
    --location "$AZURE_LOCATION" \
    --size "$DEMO_SKU" \
    --image "$VM_IMAGE" \
    --admin-username "$ADMIN_USER" \
    --ssh-key-values "${SSH_KEY_PATH}.pub" \
    --vnet-name "$VNET_NAME" \
    --subnet "$SUBNET_NAME" \
    --nsg nsg-web \
    --public-ip-sku Standard \
    --os-disk-size-gb 64 \
    --custom-data "${ci_file}" \
    --tags role=demo "demo_index=${idx}" project=hackathon \
    --output none

  local pub priv url
  if [ "$DRY_RUN" = "true" ]; then
    pub="20.0.0.$((19 + idx))"
    priv="10.42.1.$((49 + idx))"
  else
    local az
    az="$(resolve_az)"
    pub="$("$az" vm list-ip-addresses --resource-group "$AZURE_RESOURCE_GROUP" --name "$vm_name" \
      --query '[0].virtualMachine.network.publicIpAddresses[0].ipAddress' -o tsv)"
    priv="$("$az" vm list-ip-addresses --resource-group "$AZURE_RESOURCE_GROUP" --name "$vm_name" \
      --query '[0].virtualMachine.network.privateIpAddresses[0]' -o tsv)"
    [ -n "$pub" ] && [ -n "$priv" ] || die "Failed to read IPs of $vm_name"
  fi
  if [ -n "$dom" ]; then
    url="https://${dom}"
  else
    url="http://${pub}"
  fi
  printf '%s\t%s\t%s' "$pub" "$priv" "$url"
}

create_demo_fleet() {
  local cidr="$1"
  local ws1_priv="${2:-}"
  local ws3_priv="${3:-}"
  ensure_web_nsg "$cidr"
  CREATED_DEMO_LINES=()
  local i out pub priv url
  for ((i = 1; i <= DEMO_COUNT; i++)); do
    out="$(create_demo_vm_indexed "$i" "$cidr" "$ws1_priv" "$ws3_priv")"
    IFS=$'\t' read -r pub priv url <<<"$out"
    CREATED_DEMO_LINES+=("vm-hackathon-demo-${i}"$'\t'"${pub}"$'\t'"${priv}"$'\t'"${url}")
  done
}

write_team_handoff_fleet() {
  # Args: ws_tsv_multiline demo_tsv_multiline h100_ips...
  local ws_tsv="$1"
  local demo_tsv="$2"
  shift 2
  local h100_ips=("$@")
  local handoff_dir="$STATE_DIR/team-handoff"
  if [ "$DRY_RUN" = "true" ]; then
    log "[dry-run] Would write team handoff bundle to $handoff_dir (endpoints.json + connect-windows.ps1)"
    return 0
  fi

  umask 077
  mkdir -p "$handoff_dir"
  local h100_json
  h100_json="$(python3 -c 'import json, sys; print(json.dumps(sys.argv[1:]))' ${h100_ips[@]+"${h100_ips[@]}"})"

  local ws1_pub
  ws1_pub="$(python3 - "$handoff_dir/endpoints.json" "$AZURE_RESOURCE_GROUP" "$AZURE_LOCATION" \
    "$MODEL_ID" "$MODEL_DOMAIN" "$VLM_GATE_PORT" "$WORKSPACE_AGENT_PORT" "$ws_tsv" "$demo_tsv" "$h100_json" <<'PY'
import json, sys

out, rg, loc, model_id, model_domain, gate_port, wsa_port, ws_tsv, demo_tsv, h100_raw = sys.argv[1:]
ws_vms = []
for line in ws_tsv.splitlines():
    if not line.strip():
        continue
    name, role, pub, priv = line.split("\t")
    ws_vms.append({"name": name, "role": role, "public_ip": pub or None, "private_ip": priv or None})

demo_vms = []
for line in demo_tsv.splitlines():
    if not line.strip():
        continue
    name, pub, priv, url = line.split("\t")
    demo_vms.append({"name": name, "public_ip": pub or None, "private_ip": priv or None, "url": url or None})

ws1_pub = ws_vms[0]["public_ip"] if ws_vms else ""
ws1_priv = ws_vms[0]["private_ip"] if ws_vms else ""
agent_ws = next((w for w in ws_vms if w["role"] == "workspace-agent"), ws_vms[-1] if ws_vms else None)
demo1 = demo_vms[0] if demo_vms else {}

payload = {
    "resource_group": rg,
    "location": loc,
    "workspace_public_ip": ws1_pub or None,
    "workspace_vms": ws_vms,
    "agent_workspace_vm": agent_ws,
    "agent_workspace_url": f"http://{agent_ws['private_ip']}:{wsa_port}" if agent_ws and agent_ws.get("private_ip") else None,
    "h100_private_ips": json.loads(h100_raw),
    "model_id": model_id,
    "vlm_gate_vnet_url": f"http://{ws1_priv}:{gate_port}" if ws1_priv else None,
    "model_gateway_url": f"https://{model_domain}/api/vlm/v1" if model_domain else f"http://127.0.0.1:{gate_port}/api/vlm/v1 (via SSH tunnel)",
    "demo_vms": demo_vms,
    "demo_urls": [d["url"] for d in demo_vms if d.get("url")],
    "web_public_ip": demo1.get("public_ip"),
    "web_url": demo1.get("url"),
}
with open(out, "w", encoding="utf-8") as fh:
    json.dump(payload, fh, indent=2)
    fh.write("\n")
print(ws1_pub or "")
PY
)"

  if [ -n "$MODEL_DOMAIN" ]; then
    cat >"$handoff_dir/connect-windows.ps1" <<EOF
# Share securely with team members (contains HACKATHON_LLM_API_KEY; DO NOT commit to git).
& "\$PSScriptRoot\\setup-windows-hermes.ps1" \`
  -ApiBase "https://${MODEL_DOMAIN}/api/vlm/v1" \`
  -ModelId "${MODEL_ID}" \`
  -ApiKey "${HACKATHON_LLM_API_KEY}" \`
  -LaunchApp
EOF
  else
    cat >"$handoff_dir/connect-windows.ps1" <<EOF
# Share securely with team members along with hackathon_ed25519 (DO NOT commit to git).
& "\$PSScriptRoot\\setup-windows-hermes.ps1" \`
  -WorkspaceHost "${ws1_pub}" \`
  -WorkspaceUser "${ADMIN_USER}" \`
  -SshKeyPath "\$env:USERPROFILE\\.ssh\\hackathon_ed25519" \`
  -ModelId "${MODEL_ID}" \`
  -ApiKey "${HACKATHON_LLM_API_KEY}" \`
  -StartTunnel \`
  -LaunchApp
EOF
  fi
  cp "$SCRIPT_DIR/setup-windows-hermes.ps1" "$handoff_dir/setup-windows-hermes.ps1"
  chmod 600 "$handoff_dir/endpoints.json" "$handoff_dir/connect-windows.ps1"
  log "Team handoff written to $handoff_dir (outside git, mode 0600)."
}

cmd_init_key() {
  local az
  az="$(resolve_az)"
  umask 077
  [ "$DRY_RUN" = "true" ] || mkdir -p "$STATE_DIR"

  local sub_id tenant_id
  if [ "$DRY_RUN" = "true" ]; then
    sub_id="00000000-0000-0000-0000-000000000000"
    tenant_id="00000000-0000-0000-0000-000000000001"
    log "[dry-run] Would verify admin az login, register Compute/Network providers, create RG $AZURE_RESOURCE_GROUP in $AZURE_LOCATION, create SP $SP_NAME, and write $STATE_DIR/azure.env"
    az_cmd group create --name "$AZURE_RESOURCE_GROUP" --location "$AZURE_LOCATION" --output none
    az_cmd ad sp create-for-rbac --name "$SP_NAME" --role Contributor --scopes "/subscriptions/${sub_id}/resourceGroups/${AZURE_RESOURCE_GROUP}" --only-show-errors
    return 0
  fi

  local acct_json
  acct_json="$("$az" account show -o json 2>/dev/null)" || die "Not logged in as Azure admin. Run: az login --use-device-code"
  sub_id="$(python3 -c 'import json,sys; print(json.load(sys.stdin)["id"])' <<<"$acct_json")"
  tenant_id="$(python3 -c 'import json,sys; print(json.load(sys.stdin)["tenantId"])' <<<"$acct_json")"
  log "Admin session active: subscription=$sub_id tenant=$tenant_id"

  log "Registering Microsoft.Compute & Microsoft.Network providers..."
  "$az" provider register --namespace Microsoft.Compute --wait --output none
  "$az" provider register --namespace Microsoft.Network --wait --output none

  log "Creating Resource Group $AZURE_RESOURCE_GROUP in $AZURE_LOCATION..."
  "$az" group create --name "$AZURE_RESOURCE_GROUP" --location "$AZURE_LOCATION" --output none

  local quota_hint
  quota_hint="$("$az" vm list-usage --location "$AZURE_LOCATION" -o json 2>/dev/null \
    | python3 -c 'import json,sys
items=json.load(sys.stdin)
hits=[f"{i[\"name\"][\"value\"]}: {i[\"currentValue\"]}/{i[\"limit\"]}" for i in items if any(k in i.get("name",{}).get("value","").lower() for k in ("h100","ncads","nccads","dsv6","ddsv6"))]
print("; ".join(hits) if hits else "none reported")' 2>/dev/null || echo "unavailable")"
  log "VM vCPU quota in $AZURE_LOCATION: $quota_hint"

  local ssh_key="$STATE_DIR/hackathon_ed25519"
  if [ ! -f "$ssh_key" ]; then
    ssh-keygen -q -t ed25519 -N "" -C "hackathon-azure-ops" -f "$ssh_key"
    chmod 600 "$ssh_key"
    chmod 644 "${ssh_key}.pub"
    log "Generated dedicated SSH keypair $ssh_key"
  fi

  log "Creating Resource-Group-scoped Service Principal ($SP_NAME)..."
  local sp_json client_id client_secret
  sp_json="$("$az" ad sp create-for-rbac \
    --name "$SP_NAME" \
    --role Contributor \
    --scopes "/subscriptions/${sub_id}/resourceGroups/${AZURE_RESOURCE_GROUP}" \
    --only-show-errors \
    -o json)"
  client_id="$(python3 -c 'import json,sys; print(json.load(sys.stdin)["appId"])' <<<"$sp_json")"
  client_secret="$(python3 -c 'import json,sys; print(json.load(sys.stdin)["password"])' <<<"$sp_json")"
  tenant_id="$(python3 -c 'import json,sys; d=json.load(sys.stdin); print(d.get("tenant") or sys.argv[1])' "$tenant_id" <<<"$sp_json")"
  [ -n "$client_id" ] && [ -n "$client_secret" ] || die "Service Principal creation returned empty credentials."

  local llm_key wsa_key
  llm_key="hk-$(rand_hex 24)"
  wsa_key="wsa-$(rand_hex 24)"

  local env_file="$STATE_DIR/azure.env"
  cat >"$env_file" <<EOF
AZURE_TENANT_ID=${tenant_id}
AZURE_SUBSCRIPTION_ID=${sub_id}
AZURE_CLIENT_ID=${client_id}
AZURE_CLIENT_SECRET=${client_secret}
AZURE_RESOURCE_GROUP=${AZURE_RESOURCE_GROUP}
AZURE_LOCATION=${AZURE_LOCATION}
HACKATHON_LLM_API_KEY=${llm_key}
WORKSPACE_AGENT_TOKEN=${wsa_key}
SSH_KEY_PATH=${ssh_key}
EOF
  chmod 600 "$env_file"
  log "Saved scoped Azure API credentials + VLM gate & workspace agent keys to $env_file (mode 0600)."

  load_env_file
  sp_login
  log "init-key complete. You can now log out the admin account ('az logout') and run 'bootstrap-workspace'."
}

push_operator_creds_to_workspace() {
  local ws_ip="$1"
  local remote_state="/home/${ADMIN_USER}/.config/hackathon/azure-cloud"
  if [ "$DRY_RUN" = "true" ]; then
    log "[dry-run] Would copy azure.env + SSH key (0600) to ${ADMIN_USER}@${ws_ip}:${remote_state}/ via scp"
    return 0
  fi

  local ssh_bin="${SSH_BIN:-ssh}"
  local scp_bin="${SCP_BIN:-scp}"
  local ssh_opts=(-o BatchMode=yes -o StrictHostKeyChecking=accept-new -o ConnectTimeout=5 -i "$SSH_KEY_PATH")

  local remote_env
  remote_env="$(make_tmp_file)"
  sed "s|^SSH_KEY_PATH=.*|SSH_KEY_PATH=${remote_state}/hackathon_ed25519|" "$STATE_DIR/azure.env" >"$remote_env"
  if ! grep -q "^WORKSPACE_AGENT_TOKEN=" "$remote_env"; then
    printf 'WORKSPACE_AGENT_TOKEN=%s\n' "$WORKSPACE_AGENT_TOKEN" >>"$remote_env"
  fi
  chmod 600 "$remote_env"

  log "Waiting for SSH on vm-hackathon-workspace-1 (${ws_ip}) to copy operator credentials..."
  local ready=0 _
  for _ in $(seq 1 30); do
    if "$ssh_bin" "${ssh_opts[@]}" "${ADMIN_USER}@${ws_ip}" "mkdir -p '${remote_state}' && chmod 700 '${remote_state}'" >/dev/null 2>&1; then
      ready=1
      break
    fi
    sleep "${SSH_WAIT_SLEEP:-5}"
  done
  [ "$ready" -eq 1 ] || die "SSH to ${ADMIN_USER}@${ws_ip} timed out after 30 attempts."

  "$scp_bin" -q "${ssh_opts[@]}" \
    "$remote_env" \
    "${ADMIN_USER}@${ws_ip}:${remote_state}/azure.env"
  "$scp_bin" -q "${ssh_opts[@]}" \
    "$SSH_KEY_PATH" "${SSH_KEY_PATH}.pub" \
    "${ADMIN_USER}@${ws_ip}:${remote_state}/"
  "$ssh_bin" "${ssh_opts[@]}" "${ADMIN_USER}@${ws_ip}" \
    "chmod 600 '${remote_state}/azure.env' '${remote_state}/hackathon_ed25519' && chmod 644 '${remote_state}/hackathon_ed25519.pub'"
  log "Copied scoped Service Principal credentials + SSH key to Workspace-1 VM (${remote_state}, mode 0600)."
}

cmd_bootstrap_workspace() {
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
  local cidr
  cidr="$(detect_allowed_cidr)"
  ensure_network "$cidr"
  ensure_web_nsg "$cidr"

  create_workspace_fleet
  push_operator_creds_to_workspace "$CREATED_WS1_PUB"

  log "Workspace fleet (${WORKSPACE_COUNT} VMs) ready!"
  local row name role pub priv
  for row in "${CREATED_WS_LINES[@]}"; do
    IFS=$'\t' read -r name role pub priv <<<"$row"
    log "  ${name} (${role}): ssh -i $SSH_KEY_PATH ${ADMIN_USER}@${pub} (priv=${priv})"
  done
  log "  Next step - SSH into Workspace-1 and run operator scripts:"
  log "    ssh -i $SSH_KEY_PATH ${ADMIN_USER}@${CREATED_WS1_PUB}"
  log "    cd /srv/hackathon"
  log "    bash scripts/operator.sh status"
  log "    bash scripts/operator.sh h100-up --count 1 --model ${MODEL_ID}"
  log "    bash scripts/operator.sh demo-up --count ${DEMO_COUNT}"
}

cmd_provision() {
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
  local cidr
  cidr="$(detect_allowed_cidr)"
  ensure_network "$cidr"

  local h100_ips=() i ip
  for ((i = 1; i <= H100_COUNT; i++)); do
    ip="$(create_h100_vm "$i")"
    h100_ips+=("$ip")
  done

  create_workspace_fleet "${h100_ips[@]}"

  CREATED_DEMO_LINES=()
  if [ "$WITH_DEMO" = "true" ]; then
    create_demo_fleet "$cidr" "$CREATED_WS1_PRIV" "$CREATED_WS3_PRIV"
  fi

  local ws_tsv demo_tsv=""
  ws_tsv="$(printf '%s\n' "${CREATED_WS_LINES[@]}")"
  if [ "${#CREATED_DEMO_LINES[@]}" -gt 0 ]; then
    demo_tsv="$(printf '%s\n' "${CREATED_DEMO_LINES[@]}")"
  fi
  write_team_handoff_fleet "$ws_tsv" "$demo_tsv" "${h100_ips[@]}"

  log "Provision complete!"
  log "  Primary Workspace-1  : ssh -i $SSH_KEY_PATH ${ADMIN_USER}@${CREATED_WS1_PUB}"
  log "  VLM H100 IP(s)       : ${h100_ips[*]}"
  if [ "${#CREATED_DEMO_LINES[@]}" -gt 0 ]; then
    local drow dname dpub dpriv durl
    for drow in "${CREATED_DEMO_LINES[@]}"; do
      IFS=$'\t' read -r dname dpub dpriv durl <<<"$drow"
      log "  Demo VM ${dname} : ${durl} (IP: ${dpub}, priv: ${dpriv})"
    done
  fi
  log "  Windows team bundle  : $STATE_DIR/team-handoff/connect-windows.ps1"
}

cmd_scale_h100() {
  if [ "$DRY_RUN" = "true" ]; then
    HACKATHON_LLM_API_KEY="${HACKATHON_LLM_API_KEY:-hk-dryrun}"
    SSH_KEY_PATH="${SSH_KEY_PATH:-$STATE_DIR/hackathon_ed25519}"
  else
    load_env_file
  fi
  sp_login

  local h100_ips=() i ip
  for ((i = 1; i <= H100_COUNT; i++)); do
    ip="$(create_h100_vm "$i")"
    h100_ips+=("$ip")
  done

  local nginx_conf b64_conf
  nginx_conf="$(render_nginx_upstream "${h100_ips[@]}")"
  b64_conf="$(printf '%s' "$nginx_conf" | base64 -w0)"
  log "Refreshing nginx VLM Gate pool on vm-hackathon-workspace-1 (${h100_ips[*]})..."
  az_cmd vm run-command invoke \
    --resource-group "$AZURE_RESOURCE_GROUP" \
    --name vm-hackathon-workspace-1 \
    --command-id RunShellScript \
    --scripts "printf '%s' '${b64_conf}' | base64 -d >/etc/nginx/conf.d/hackathon-vllm.conf && nginx -t && systemctl reload nginx" \
    --output none
  log "Scaled VLM H100 pool to ${#h100_ips[@]} node(s): ${h100_ips[*]}"
}

cmd_demo() {
  if [ "$DRY_RUN" = "true" ]; then
    HACKATHON_LLM_API_KEY="${HACKATHON_LLM_API_KEY:-hk-dryrun}"
    WORKSPACE_AGENT_TOKEN="${WORKSPACE_AGENT_TOKEN:-wsa-dryrun}"
    SSH_KEY_PATH="${SSH_KEY_PATH:-$STATE_DIR/hackathon_ed25519}"
  else
    load_env_file
  fi
  sp_login
  local cidr
  cidr="$(detect_allowed_cidr)"
  ensure_network "$cidr"
  create_demo_fleet "$cidr" "" ""
  local drow dname dpub dpriv durl
  for drow in "${CREATED_DEMO_LINES[@]}"; do
    IFS=$'\t' read -r dname dpub dpriv durl <<<"$drow"
    log "Demo VM ${dname} ready: ${durl} (IP: ${dpub})"
  done
}

cmd_teardown() {
  if [ "$DRY_RUN" = "true" ]; then
    log "[dry-run] Would authenticate with SP API key and delete Resource Group $AZURE_RESOURCE_GROUP"
    az_cmd group delete --name "$AZURE_RESOURCE_GROUP" --yes --no-wait
    return 0
  fi
  load_env_file
  sp_login
  log "Deleting Resource Group $AZURE_RESOURCE_GROUP (all VMs, GPUs, disks, IPs)..."
  az_cmd group delete --name "$AZURE_RESOURCE_GROUP" --yes --no-wait
  log "Teardown initiated for $AZURE_RESOURCE_GROUP."
}

cmd_verify_local() {
  log "=== Verifying hackathon cloud stack components on repository machine ($(hostname)) ==="

  [ -d "$REPO_ROOT/.git" ] || die "Repo root not a git checkout: $REPO_ROOT"
  [ -f "$SCRIPT_DIR/setup-windows-hermes.ps1" ] || die "Missing Windows Hermes script"
  [ -f "$SCRIPT_DIR/vlm_gate.py" ] || die "Missing vendored scripts/vlm_gate.py"
  [ -f "$REPO_ROOT/docker/docker-compose.standalone.yml" ] || die "Missing standalone Compose overlay"
  log "[1/5] Central workspace repo + scripts/vlm_gate.py OK ($REPO_ROOT)"

  local tmp_ci_h100 tmp_ci_ws1 tmp_ci_ws3 tmp_ci_demo
  tmp_ci_h100="$(make_tmp_file)"
  tmp_ci_ws1="$(make_tmp_file)"
  tmp_ci_ws3="$(make_tmp_file)"
  tmp_ci_demo="$(make_tmp_file)"
  HACKATHON_LLM_API_KEY="hk-verify-local"
  WORKSPACE_AGENT_TOKEN="wsa-verify-local"
  render_h100_cloud_init "$tmp_ci_h100" "vm-hackathon-h100-1"
  render_workspace_cloud_init "$tmp_ci_ws1" "1" "10.42.1.21" "false" "10.42.1.10" "10.42.1.11"
  render_workspace_cloud_init "$tmp_ci_ws3" "3" "10.42.1.21" "true" "10.42.1.10"
  render_demo_cloud_init "$tmp_ci_demo" "demo1.example.com" "10.42.1.21" "10.42.1.23"
  bash -n "$tmp_ci_h100" && bash -n "$tmp_ci_ws1" && bash -n "$tmp_ci_ws3" && bash -n "$tmp_ci_demo"
  log "[2/5] Cloud-init scripts (VLM + vlm-gate, Workspaces 1..3 + Hermes, Demo VMs) pass bash -n"

  if command -v docker >/dev/null 2>&1; then
    (
      cd "$REPO_ROOT"
      POSTGRES_PASSWORD=check FLOWABLE_PASSWORD=check INGEST_TOKEN=check INTERNAL_BPMN_TOKEN=check \
        docker compose -f docker/docker-compose.dashboard.yml -f docker/docker-compose.standalone.yml config >/dev/null
    )
    log "[3/5] docker-compose.dashboard.yml + docker-compose.standalone.yml renders cleanly"
  else
    warn "[3/5] docker not installed; skipped compose config check"
  fi

  local hermes_bin=""
  if hermes_bin="$(resolve_hermes)"; then
    local api_key=""
    if [ -n "${VLM_API_KEY:-}" ]; then
      api_key="$VLM_API_KEY"
    elif [ -f "$LOCAL_MODEL_KEY_FILE" ]; then
      api_key="$(sed -n 's/^VLM_API_KEY=//p' "$LOCAL_MODEL_KEY_FILE" | head -n1 | tr -d "\"'\r")"
    fi
    local models_json=""
    if [ -n "$api_key" ]; then
      models_json="$(curl -fsS --max-time 5 -H "Authorization: Bearer $api_key" "${LOCAL_MODEL_API%/}/models" 2>/dev/null || true)"
    else
      models_json="$(curl -fsS --max-time 5 "${LOCAL_MODEL_API%/}/models" 2>/dev/null || true)"
    fi

    if [ -n "$models_json" ]; then
      local chosen_model="$LOCAL_MODEL_ID"
      if [ -z "$chosen_model" ]; then
        chosen_model="$(python3 -c 'import json,sys; d=json.load(sys.stdin).get("data") or []; print(d[0]["id"] if d else "")' <<<"$models_json")"
      fi
      [ -n "$chosen_model" ] || die "Model endpoint returned no models"

      local tmp_hermes
      tmp_hermes="$(make_tmp_dir)"
      render_hermes_config "${LOCAL_MODEL_API%/}" "$chosen_model" "HACKATHON_LLM_API_KEY" >"$tmp_hermes/config.yaml"
      printf 'HACKATHON_LLM_API_KEY=%s\n' "${api_key:-local-no-key}" >"$tmp_hermes/.env"
      chmod 600 "$tmp_hermes/config.yaml" "$tmp_hermes/.env"

      local reply
      reply="$(HERMES_HOME="$tmp_hermes" "$hermes_bin" chat -Q --provider vlm-gate -m "$chosen_model" \
        -q "Reply with exactly one word: HACKATHON_OK" 2>&1)"
      if [[ "$reply" == *HACKATHON_OK* ]]; then
        log "[4/5] Live Hermes CLI -> ${LOCAL_MODEL_API%/} ($chosen_model) round-trip PASSED (HACKATHON_OK)"
      else
        die "Hermes CLI did not return expected probe token. Output: $reply"
      fi
    else
      warn "[4/5] Model endpoint ${LOCAL_MODEL_API%/}/models unreachable; verified Hermes CLI binary ($("$hermes_bin" --version | head -n1))"
    fi
  else
    warn "[4/5] hermes CLI not installed on this machine; skipped live Hermes inference probe"
  fi

  local healthz api_health
  healthz="$(curl -fsS --max-time 5 "${LOCAL_WEB_URL%/}/healthz" 2>/dev/null || true)"
  api_health="$(curl -fsS --max-time 5 "${LOCAL_WEB_URL%/}/api/health" 2>/dev/null || true)"
  if [ "$healthz" = "ok" ] && [[ "$api_health" == *'"status":"ok"'* ]]; then
    log "[5/5] Live page-serving stack healthy at ${LOCAL_WEB_URL%/} ($api_health)"
  else
    warn "[5/5] Live web URL ${LOCAL_WEB_URL%/} did not respond OK (healthz='$healthz')"
  fi

  log "=== verify-local complete ==="
}

# ---- Parse arguments (only when executed directly, not when sourced by scripts/operator.sh) ----
if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  [ $# -ge 1 ] || { usage >&2; exit 2; }
  CMD="$1"
  shift

  case "$CMD" in
    -h|--help) usage; exit 0 ;;
    init-key|bootstrap-workspace|provision|all|scale-h100|demo|web|verify-local|teardown) ;;
    *) usage >&2; die "Unknown command: $CMD" ;;
  esac

  while [ $# -gt 0 ]; do
    case "$1" in
      --state-dir) STATE_DIR="$2"; shift 2 ;;
      --rg) AZURE_RESOURCE_GROUP="$2"; shift 2 ;;
      --location) AZURE_LOCATION="$2"; shift 2 ;;
      --gpu-location) GPU_LOCATION="$2"; shift 2 ;;
      --sp-name) SP_NAME="$2"; shift 2 ;;
      --admin-user) ADMIN_USER="$2"; shift 2 ;;
      --repo-url) REPO_URL="$2"; shift 2 ;;
      --repo-branch) REPO_BRANCH="$2"; shift 2 ;;
      --workspace-sku) WORKSPACE_SKU="$2"; shift 2 ;;
      --workspace-count) WORKSPACE_COUNT="$2"; shift 2 ;;
      --h100-sku) H100_SKU="$2"; shift 2 ;;
      --h100-count) H100_COUNT="$2"; shift 2 ;;
      --spot) H100_SPOT="true"; shift ;;
      --model) MODEL_ID="$2"; MODEL_ID_EXPLICIT="true"; shift 2 ;;
      --vllm-image) VLLM_IMAGE="$2"; shift 2 ;;
      --max-model-len) MAX_MODEL_LEN="$2"; shift 2 ;;
      --hf-token) HF_TOKEN="$2"; shift 2 ;;
      --with-demo|--with-web) WITH_DEMO="true"; shift ;;
      --demo-sku|--web-sku) DEMO_SKU="$2"; shift 2 ;;
      --demo-count) DEMO_COUNT="$2"; shift 2 ;;
      --demo-domains|--web-domain) DEMO_DOMAINS="$2"; shift 2 ;;
      --model-domain) MODEL_DOMAIN="$2"; shift 2 ;;
      --allowed-cidr) ALLOWED_CIDR="$2"; shift 2 ;;
      --model-api) LOCAL_MODEL_API="$2"; shift 2 ;;
      --web-url) LOCAL_WEB_URL="$2"; shift 2 ;;
      --dry-run) DRY_RUN="true"; shift ;;
      -h|--help) usage; exit 0 ;;
      *) die "Unknown option: $1" ;;
    esac
  done

  [[ "$WORKSPACE_COUNT" =~ ^[1-9][0-9]*$ ]] || die "--workspace-count must be a positive integer (got: $WORKSPACE_COUNT)"
  [[ "$DEMO_COUNT" =~ ^[1-9][0-9]*$ ]] || die "--demo-count must be a positive integer (got: $DEMO_COUNT)"
  [[ "$H100_COUNT" =~ ^[1-9][0-9]*$ ]] || die "--h100-count must be a positive integer (got: $H100_COUNT)"
  [[ "$MAX_MODEL_LEN" =~ ^[1-9][0-9]*$ ]] || die "--max-model-len must be a positive integer (got: $MAX_MODEL_LEN)"

  case "$CMD" in
    init-key) cmd_init_key ;;
    bootstrap-workspace) cmd_bootstrap_workspace ;;
    provision) cmd_provision ;;
    all) cmd_init_key; cmd_provision ;;
    scale-h100) cmd_scale_h100 ;;
    demo|web) cmd_demo ;;
    verify-local) cmd_verify_local ;;
    teardown) cmd_teardown ;;
  esac
fi
