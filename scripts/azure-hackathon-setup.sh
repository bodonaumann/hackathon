#!/usr/bin/env bash
# azure-hackathon-setup.sh — Provision a clean Azure account for the hackathon:
#   1. init-key     : (Admin login) Create RG + scoped Service Principal API key + SSH key + LLM bearer key.
#   2. provision    : (SP API key ONLY) Provision VNet, H100 GPU VM(s) running vLLM, Central Workspace VM
#                     (central repo + Hermes CLI + H100 nginx pool), optional Web VM serving the dashboard,
#                     and Windows team handoff bundle.
#   3. all          : Run init-key then provision end-to-end.
#   4. scale-h100   : (SP API key) Add H100 GPU VM(s) and refresh the Workspace VM nginx upstream pool.
#   5. web          : (SP API key) Provision/update only the page-serving Web VM.
#   6. verify-local : Prove workspace + Hermes CLI + model endpoint + web dashboard stack on this repo machine.
#   7. teardown     : (SP API key) Delete the hackathon Resource Group and all Azure VMs/disks/IPs.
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

WORKSPACE_SKU="${WORKSPACE_SKU:-Standard_D4s_v6}"
H100_SKU="${H100_SKU:-Standard_NCC40ads_H100_v5}"
H100_COUNT="${H100_COUNT:-1}"
H100_SPOT="${H100_SPOT:-false}"
WEB_SKU="${WEB_SKU:-Standard_D2s_v6}"
WITH_WEB="${WITH_WEB:-false}"
WEB_DOMAIN="${WEB_DOMAIN:-}"
MODEL_DOMAIN="${MODEL_DOMAIN:-}"

MODEL_ID="${MODEL_ID:-Qwen/Qwen3-32B-FP8}"
VLLM_IMAGE="${VLLM_IMAGE:-vllm/vllm-openai:latest}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-32768}"
HF_TOKEN="${HF_TOKEN:-}"
ALLOWED_CIDR="${ALLOWED_CIDR:-}"

VM_IMAGE="${VM_IMAGE:-Canonical:ubuntu-24_04-lts:server:latest}"
VNET_NAME="${VNET_NAME:-vnet-hackathon}"
SUBNET_NAME="${SUBNET_NAME:-snet-main}"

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
  init-key            Create RG, scoped Service Principal (API key), SSH key, and LLM bearer key (uses admin az login).
  bootstrap-workspace Recommended: use SP API key to create VNet, NSGs, and ONLY the Central Workspace VM (with az CLI,
                      Hermes CLI, /srv/hackathon, and scoped SP creds copied over SSH) as the operator base.
  provision           One-shot fallback: create VNet, H100 VM(s), Workspace VM, optional Web VM, and team bundle from laptop.
  all                 Run init-key followed by provision.
  scale-h100          Ensure --h100-count H100 VMs exist and refresh Workspace VM nginx pool (uses SP API key).
  web                 Provision only the page-serving Web VM (uses SP API key).
  verify-local        Prove workspace, Hermes CLI -> model endpoint, standalone Compose, and live page on this machine.
  teardown            Delete the Resource Group and all Azure resources (uses SP API key).

Options:
  --state-dir PATH       Local secret/state dir outside git (default: ~/.config/hackathon/azure-cloud)
  --rg NAME              Azure Resource Group (default: rg-hackathon)
  --location REGION      Azure region (default: eastus2; also check centralus, swedencentral, westeurope for quota)
  --sp-name NAME         Service Principal display name (default: sp-hackathon-ops)
  --admin-user USER      Linux VM admin username (default: hackathon)
  --repo-url URL         Central git repo URL (default: https://github.com/bodonaumann/hackathon.git)
  --repo-branch BRANCH   Git branch to check out on VMs (default: main)
  --workspace-sku SKU    Workspace VM SKU (default: Standard_D4s_v6)
  --h100-sku SKU         H100 VM SKU (default: Standard_NCC40ads_H100_v5; non-confidential: Standard_NC40ads_H100_v5)
  --h100-count N         Number of H100 VMs to spin up (default: 1)
  --spot                 Use Azure Spot priority for H100 VMs (cheaper, preemptible)
  --model ID             HuggingFace model ID for vLLM (default: Qwen/Qwen3-32B-FP8)
  --vllm-image IMAGE     vLLM container image (default: vllm/vllm-openai:latest)
  --max-model-len N      vLLM --max-model-len (default: 32768)
  --hf-token TOKEN       Optional HuggingFace token for gated models
  --with-web             Also provision the dedicated page-serving Web VM
  --web-sku SKU          Web VM SKU (default: Standard_D2s_v6)
  --web-domain HOST      Public DNS domain for automatic Caddy HTTPS on Web VM (optional)
  --model-domain HOST    Optional DNS domain for direct HTTPS model gateway on Workspace VM
  --allowed-cidr CIDR    CIDR allowed for SSH (default: auto-detect caller public IP /32)
  --model-api URL        (verify-local) OpenAI-compatible base URL (default: http://172.16.62.253:8787/api/vlm/v1)
  --web-url URL          (verify-local) Live dashboard URL to probe (default: https://hackathon.naumann.cloud)
  --dry-run              Print planned commands & validate generated configs without calling mutating Azure ops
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
      case "$a" in
        *AZURE_CLIENT_SECRET*|*-p) printf ' %q' "$a" >&2 ;;
        *) printf ' %q' "$a" >&2 ;;
      esac
    done
    printf '\n' >&2
    return 0
  fi
  "$az" "$@"
}

load_env_file() {
  local env_file="$STATE_DIR/azure.env"
  [ -f "$env_file" ] || die "Missing $env_file — run 'init-key' first."
  # shellcheck disable=SC1090
  set -a && source "$env_file" && set +a
  [ -n "${AZURE_TENANT_ID:-}" ] || die "AZURE_TENANT_ID missing in $env_file"
  [ -n "${AZURE_SUBSCRIPTION_ID:-}" ] || die "AZURE_SUBSCRIPTION_ID missing in $env_file"
  [ -n "${AZURE_CLIENT_ID:-}" ] || die "AZURE_CLIENT_ID missing in $env_file"
  [ -n "${AZURE_CLIENT_SECRET:-}" ] || die "AZURE_CLIENT_SECRET missing in $env_file"
  [ -n "${HACKATHON_LLM_API_KEY:-}" ] || die "HACKATHON_LLM_API_KEY missing in $env_file"
  [ -n "${SSH_KEY_PATH:-}" ] || die "SSH_KEY_PATH missing in $env_file"
}

sp_login() {
  # Isolate Service Principal credentials so we prove provisioning never relies on the admin az session.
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

render_hermes_config() {
  local api_url="$1"
  local model_id="$2"
  local key_env="${3:-HACKATHON_LLM_API_KEY}"
  cat <<EOF
model:
  default: ${model_id}
  provider: h100-cluster
providers:
  h100-cluster:
    name: Hackathon H100 vLLM Cluster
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
  # Args: 0 or more H100 private IPs
  if [ "$#" -eq 0 ]; then
    cat <<'EOF'
server {
    listen 127.0.0.1:8000;
    server_name _;

    location / {
        default_type application/json;
        return 503 '{"error":"no H100 VMs provisioned yet - run scripts/operator.sh h100-up"}\n';
    }
}
EOF
    return
  fi
  local ip
  printf 'upstream hackathon_vllm_pool {\n'
  printf '    least_conn;\n'
  for ip in "$@"; do
    printf '    server %s:8000 max_fails=2 fail_timeout=15s;\n' "$ip"
  done
  printf '}\n\n'
  cat <<'EOF'
server {
    listen 127.0.0.1:8000;
    server_name _;
    client_max_body_size 32m;

    location / {
        proxy_pass http://hackathon_vllm_pool;
        proxy_http_version 1.1;
        proxy_set_header Connection "";
        proxy_set_header Host $host;
        proxy_buffering off;
        proxy_read_timeout 600s;
        proxy_next_upstream error timeout http_502 http_503 http_504;
    }
}
EOF
}

render_h100_cloud_init() {
  local out_file="$1"
  cat >"$out_file" <<EOF
#!/usr/bin/env bash
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive

# Install NVIDIA open server driver + Docker + NVIDIA Container Toolkit
if ! command -v nvidia-smi >/dev/null 2>&1; then
  KVER="\$(uname -r)"
  apt-get update -qq
  MOD_PKG="\$(apt-cache search "^linux-modules-nvidia-5[5-9][0-9]-server-open-\${KVER}\$" | awk '{print \$1}' | sort -V | tail -n1)"
  if [ -z "\$MOD_PKG" ]; then
    MOD_PKG="\$(apt-cache search "^linux-modules-nvidia-[0-9]+-server-open-\${KVER}\$" | awk '{print \$1}' | sort -V | tail -n1)"
  fi
  VER="\$(echo "\$MOD_PKG" | sed -E 's/^linux-modules-nvidia-([0-9]+)-server-open-.*/\\1/')"
  apt-get install -y -qq curl gnupg ca-certificates docker.io "\$MOD_PKG" "nvidia-utils-\${VER}-server" "libnvidia-compute-\${VER}-server"
  curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit.gpg
  curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
    | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit.gpg] https://#g' \
    > /etc/apt/sources.list.d/nvidia-container-toolkit.list
  apt-get update -qq && apt-get install -y -qq nvidia-container-toolkit
  nvidia-ctk runtime configure --runtime=docker
  systemctl enable --now docker
  modprobe nvidia || true
  modprobe nvidia_uvm || true
fi

mkdir -p /var/cache/hackathon-hf
docker rm -f hackathon-vllm >/dev/null 2>&1 || true
docker run -d --name hackathon-vllm --restart unless-stopped \
  --shm-size=16g --gpus all \
  -p 0.0.0.0:8000:8000 \
  -v /var/cache/hackathon-hf:/root/.cache/huggingface \
  -e HUGGING_FACE_HUB_TOKEN='${HF_TOKEN}' \
  '${VLLM_IMAGE}' \
  --host 0.0.0.0 --port 8000 \
  --model '${MODEL_ID}' \
  --api-key '${HACKATHON_LLM_API_KEY}' \
  --trust-remote-code \
  --gpu-memory-utilization 0.92 \
  --max-model-len '${MAX_MODEL_LEN}'
EOF
}

render_workspace_cloud_init() {
  local out_file="$1"
  shift
  local h100_ips=("$@")
  local nginx_conf hermes_cfg
  nginx_conf="$(render_nginx_upstream ${h100_ips[@]+"${h100_ips[@]}"})"
  hermes_cfg="$(render_hermes_config "http://127.0.0.1:8000/v1" "$MODEL_ID" "HACKATHON_LLM_API_KEY")"

  cat >"$out_file" <<EOF
#!/usr/bin/env bash
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive

apt-get update -qq
apt-get install -y -qq git curl jq ca-certificates nginx tmux python3 python3-venv

# Install Azure CLI so scripts/operator.sh can manage H100 & Web VMs directly from Workspace VM
if ! command -v az >/dev/null 2>&1; then
  curl -sL https://aka.ms/InstallAzureCLIDeb | bash
fi

# Configure nginx round-robin proxy to Azure H100 private VNet pool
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

# Optional HTTPS gateway for direct Windows laptop connections without SSH tunnel
if [ -n '${MODEL_DOMAIN}' ]; then
  apt-get install -y -qq debian-keyring debian-archive-keyring apt-transport-https
  curl -1sLf 'https://dl.cloudsmith.io/public/caddy/stable/gpg.key' | gpg --dearmor -o /usr/share/keyrings/caddy-stable-archive-keyring.gpg
  curl -1sLf 'https://dl.cloudsmith.io/public/caddy/stable/debian.deb.txt' > /etc/apt/sources.list.d/caddy-stable.list
  apt-get update -qq && apt-get install -y -qq caddy
  cat >/etc/caddy/Caddyfile <<CADDY_EOF
${MODEL_DOMAIN} {
    reverse_proxy 127.0.0.1:8000 {
        flush_interval -1
    }
}
CADDY_EOF
  systemctl enable --now caddy
  systemctl reload caddy
fi

# Provision central workspace repo
mkdir -p /srv/hackathon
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

# Pre-configure Hermes CLI for the central workspace user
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
}

render_web_cloud_init() {
  local out_file="$1"
  local site_addr="${WEB_DOMAIN:-:80}"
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
DEMO_GENERATOR_ENABLED=true
WEB_SITE_ADDRESS=${site_addr}
ENV_EOF
  chown "${ADMIN_USER}:${ADMIN_USER}" /etc/hackathon/demo.env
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
  log "Ensuring VNet ($VNET_NAME) and tight NSGs (SSH allowed from $cidr; vLLM :8000 VNet-only)..."
  az_cmd network vnet create \
    --resource-group "$AZURE_RESOURCE_GROUP" \
    --name "$VNET_NAME" \
    --location "$AZURE_LOCATION" \
    --address-prefixes 10.42.0.0/16 \
    --subnet-name "$SUBNET_NAME" \
    --subnet-prefixes 10.42.1.0/24 \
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
    --name allow-vllm-vnet --priority 110 --direction Inbound --access Allow --protocol Tcp \
    --source-address-prefixes VirtualNetwork --destination-port-ranges 8000 --output none
  az_cmd network nsg rule create --resource-group "$AZURE_RESOURCE_GROUP" --nsg-name nsg-h100 \
    --name deny-vllm-internet --priority 200 --direction Inbound --access Deny --protocol Tcp \
    --source-address-prefixes Internet --destination-port-ranges 8000 --output none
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

create_h100_vm() {
  local idx="$1"
  local vm_name="vm-hackathon-h100-${idx}"
  local ci_file
  ci_file="$(make_tmp_file)"
  render_h100_cloud_init "$ci_file"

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

  log "Creating H100 GPU VM $vm_name ($H100_SKU, image=$vm_img, model=$MODEL_ID, spot=$H100_SPOT)..."
  az_cmd vm create \
    --resource-group "$AZURE_RESOURCE_GROUP" \
    --name "$vm_name" \
    --location "$AZURE_LOCATION" \
    --size "$H100_SKU" \
    --image "$vm_img" \
    --admin-username "$ADMIN_USER" \
    --ssh-key-values "${SSH_KEY_PATH}.pub" \
    --vnet-name "$VNET_NAME" \
    --subnet "$SUBNET_NAME" \
    --nsg nsg-h100 \
    --public-ip-address "" \
    --os-disk-size-gb 256 \
    --custom-data "${ci_file}" \
    --tags role=h100 project=hackathon \
    "${extra_args[@]}" \
    --output none

  if [ "$DRY_RUN" = "true" ]; then
    printf '10.42.1.%d' "$((9 + idx))"
    return
  fi
  local az ip
  az="$(resolve_az)"
  ip="$("$az" vm list-ip-addresses --resource-group "$AZURE_RESOURCE_GROUP" --name "$vm_name" \
    --query '[0].virtualMachine.network.privateIpAddresses[0]' -o tsv)"
  [ -n "$ip" ] || die "Failed to read private IP of $vm_name"
  printf '%s' "$ip"
}

create_workspace_vm() {
  local h100_ips=("$@")
  local ci_file
  ci_file="$(make_tmp_file)"
  render_workspace_cloud_init "$ci_file" ${h100_ips[@]+"${h100_ips[@]}"}

  log "Creating Central Workspace VM vm-hackathon-workspace ($WORKSPACE_SKU)..."
  az_cmd vm create \
    --resource-group "$AZURE_RESOURCE_GROUP" \
    --name vm-hackathon-workspace \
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
    --tags role=workspace project=hackathon \
    --output none

  if [ "$DRY_RUN" = "true" ]; then
    printf '20.0.0.10'
    return
  fi
  local az ip
  az="$(resolve_az)"
  ip="$("$az" vm list-ip-addresses --resource-group "$AZURE_RESOURCE_GROUP" --name vm-hackathon-workspace \
    --query '[0].virtualMachine.network.publicIpAddresses[0].ipAddress' -o tsv)"
  [ -n "$ip" ] || die "Failed to read public IP of vm-hackathon-workspace"
  printf '%s' "$ip"
}

create_web_vm() {
  local cidr="$1"
  ensure_web_nsg "$cidr"
  local ci_file
  ci_file="$(make_tmp_file)"
  render_web_cloud_init "$ci_file"

  log "Creating Page-Serving Web VM vm-hackathon-web ($WEB_SKU, domain=${WEB_DOMAIN:-<ip-http>})..."
  az_cmd vm create \
    --resource-group "$AZURE_RESOURCE_GROUP" \
    --name vm-hackathon-web \
    --location "$AZURE_LOCATION" \
    --size "$WEB_SKU" \
    --image "$VM_IMAGE" \
    --admin-username "$ADMIN_USER" \
    --ssh-key-values "${SSH_KEY_PATH}.pub" \
    --vnet-name "$VNET_NAME" \
    --subnet "$SUBNET_NAME" \
    --nsg nsg-web \
    --public-ip-sku Standard \
    --os-disk-size-gb 64 \
    --custom-data "${ci_file}" \
    --tags role=web project=hackathon \
    --output none

  if [ "$DRY_RUN" = "true" ]; then
    printf '20.0.0.20'
    return
  fi
  local az ip
  az="$(resolve_az)"
  ip="$("$az" vm list-ip-addresses --resource-group "$AZURE_RESOURCE_GROUP" --name vm-hackathon-web \
    --query '[0].virtualMachine.network.publicIpAddresses[0].ipAddress' -o tsv)"
  [ -n "$ip" ] || die "Failed to read public IP of vm-hackathon-web"
  printf '%s' "$ip"
}

write_team_handoff() {
  local workspace_ip="$1"
  local web_ip="$2"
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
  h100_json="$(python3 -c 'import json, sys; print(json.dumps(sys.argv[1:]))' "${h100_ips[@]}")"
  local web_url=""
  if [ -n "$WEB_DOMAIN" ]; then
    web_url="https://${WEB_DOMAIN}"
  elif [ -n "$web_ip" ]; then
    web_url="http://${web_ip}"
  fi

  python3 - "$handoff_dir/endpoints.json" "$AZURE_RESOURCE_GROUP" "$AZURE_LOCATION" \
    "$workspace_ip" "$web_ip" "$web_url" "$MODEL_ID" "$MODEL_DOMAIN" "$h100_json" <<'PY'
import json, sys
out, rg, loc, ws_ip, web_ip, web_url, model_id, model_domain, h100_raw = sys.argv[1:]
payload = {
    "resource_group": rg,
    "location": loc,
    "workspace_public_ip": ws_ip,
    "h100_private_ips": json.loads(h100_raw),
    "model_id": model_id,
    "model_gateway_url": f"https://{model_domain}/v1" if model_domain else "http://127.0.0.1:8000/v1 (via SSH tunnel)",
    "web_public_ip": web_ip or None,
    "web_url": web_url or None,
}
with open(out, "w", encoding="utf-8") as fh:
    json.dump(payload, fh, indent=2)
    fh.write("\n")
PY

  if [ -n "$MODEL_DOMAIN" ]; then
    cat >"$handoff_dir/connect-windows.ps1" <<EOF
# Share securely with team members (contains HACKATHON_LLM_API_KEY; DO NOT commit to git).
& "\$PSScriptRoot\\setup-windows-hermes.ps1" \`
  -ApiBase "https://${MODEL_DOMAIN}/v1" \`
  -ModelId "${MODEL_ID}" \`
  -ApiKey "${HACKATHON_LLM_API_KEY}" \`
  -LaunchApp
EOF
  else
    cat >"$handoff_dir/connect-windows.ps1" <<EOF
# Share securely with team members along with hackathon_ed25519 (DO NOT commit to git).
& "\$PSScriptRoot\\setup-windows-hermes.ps1" \`
  -WorkspaceHost "${workspace_ip}" \`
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

  # Advisory H100 quota check so admin sees quota gaps before waiting for VM deploy.
  local quota_hint
  quota_hint="$("$az" vm list-usage --location "$AZURE_LOCATION" -o json 2>/dev/null \
    | python3 -c 'import json,sys
items=json.load(sys.stdin)
hits=[f"{i[\"name\"][\"value\"]}: {i[\"currentValue\"]}/{i[\"limit\"]}" for i in items if "h100" in i.get("name",{}).get("value","").lower() or "ncads" in i.get("name",{}).get("value","").lower()]
print("; ".join(hits) if hits else "none reported")' 2>/dev/null || echo "unavailable")"
  log "GPU vCPU quota in $AZURE_LOCATION: $quota_hint"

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

  local llm_key
  llm_key="hk-$(rand_hex 24)"

  local env_file="$STATE_DIR/azure.env"
  cat >"$env_file" <<EOF
AZURE_TENANT_ID=${tenant_id}
AZURE_SUBSCRIPTION_ID=${sub_id}
AZURE_CLIENT_ID=${client_id}
AZURE_CLIENT_SECRET=${client_secret}
AZURE_RESOURCE_GROUP=${AZURE_RESOURCE_GROUP}
AZURE_LOCATION=${AZURE_LOCATION}
HACKATHON_LLM_API_KEY=${llm_key}
SSH_KEY_PATH=${ssh_key}
EOF
  chmod 600 "$env_file"
  log "Saved scoped Azure API credentials + LLM bearer key to $env_file (mode 0600)."

  # Immediately prove the new Service Principal API key authenticates on its own.
  load_env_file
  sp_login
  log "init-key complete. You can now log out the admin account ('az logout') and run 'provision'."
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
  chmod 600 "$remote_env"

  log "Waiting for SSH on vm-hackathon-workspace (${ws_ip}) to copy operator credentials..."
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
  log "Copied scoped Service Principal credentials + SSH key to Workspace VM (${remote_state}, mode 0600)."
}

cmd_bootstrap_workspace() {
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
  local cidr
  cidr="$(detect_allowed_cidr)"
  ensure_network "$cidr"
  ensure_web_nsg "$cidr"

  local ws_ip
  ws_ip="$(create_workspace_vm)"
  push_operator_creds_to_workspace "$ws_ip"

  log "Workspace VM base ready!"
  log "  Next step — SSH into Workspace VM and run operator scripts from there:"
  log "    ssh -i $SSH_KEY_PATH ${ADMIN_USER}@${ws_ip}"
  log "    cd /srv/hackathon"
  log "    bash scripts/operator.sh status"
  log "    bash scripts/operator.sh h100-up --count 1 --model ${MODEL_ID}"
  log "    bash scripts/operator.sh web-up --domain <your-domain>"
  log "    bash scripts/operator.sh team-bundle"
}

cmd_provision() {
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
  local cidr
  cidr="$(detect_allowed_cidr)"
  ensure_network "$cidr"

  local h100_ips=() i ip
  for ((i = 1; i <= H100_COUNT; i++)); do
    ip="$(create_h100_vm "$i")"
    h100_ips+=("$ip")
  done

  local ws_ip web_ip=""
  ws_ip="$(create_workspace_vm "${h100_ips[@]}")"

  if [ "$WITH_WEB" = "true" ]; then
    web_ip="$(create_web_vm "$cidr")"
  fi

  write_team_handoff "$ws_ip" "$web_ip" "${h100_ips[@]}"

  log "Provision complete!"
  log "  Central Workspace VM : ssh -i $SSH_KEY_PATH ${ADMIN_USER}@${ws_ip}"
  log "  H100 private IP(s)   : ${h100_ips[*]}"
  if [ -n "$web_ip" ]; then
    log "  Page-Serving Web VM  : ${WEB_DOMAIN:+https://$WEB_DOMAIN (IP: $web_ip)}${WEB_DOMAIN:-http://$web_ip}"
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

  local nginx_conf
  nginx_conf="$(render_nginx_upstream "${h100_ips[@]}")"
  local b64_conf
  b64_conf="$(printf '%s' "$nginx_conf" | base64 -w0)"
  log "Refreshing nginx H100 pool on vm-hackathon-workspace (${h100_ips[*]})..."
  az_cmd vm run-command invoke \
    --resource-group "$AZURE_RESOURCE_GROUP" \
    --name vm-hackathon-workspace \
    --command-id RunShellScript \
    --scripts "printf '%s' '${b64_conf}' | base64 -d >/etc/nginx/conf.d/hackathon-vllm.conf && nginx -t && systemctl reload nginx" \
    --output none
  log "Scaled H100 pool to ${#h100_ips[@]} node(s): ${h100_ips[*]}"
}

cmd_web() {
  if [ "$DRY_RUN" = "true" ]; then
    SSH_KEY_PATH="${SSH_KEY_PATH:-$STATE_DIR/hackathon_ed25519}"
  else
    load_env_file
  fi
  sp_login
  local cidr web_ip
  cidr="$(detect_allowed_cidr)"
  ensure_network "$cidr"
  web_ip="$(create_web_vm "$cidr")"
  log "Web VM ready: ${WEB_DOMAIN:+https://$WEB_DOMAIN (IP: $web_ip)}${WEB_DOMAIN:-http://$web_ip}"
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

  # 1. Central workspace repo check
  [ -d "$REPO_ROOT/.git" ] || die "Repo root not a git checkout: $REPO_ROOT"
  [ -f "$SCRIPT_DIR/setup-windows-hermes.ps1" ] || die "Missing Windows Hermes script"
  [ -f "$REPO_ROOT/docker/docker-compose.standalone.yml" ] || die "Missing standalone Compose overlay"
  log "[1/5] Central workspace repo OK ($REPO_ROOT)"

  # 2. Cloud-init rendering & nginx upstream validation
  local tmp_ci_h100 tmp_ci_ws tmp_ci_web
  tmp_ci_h100="$(make_tmp_file)"
  tmp_ci_ws="$(make_tmp_file)"
  tmp_ci_web="$(make_tmp_file)"
  HACKATHON_LLM_API_KEY="hk-verify-local"
  render_h100_cloud_init "$tmp_ci_h100"
  render_workspace_cloud_init "$tmp_ci_ws" "10.42.1.10" "10.42.1.11"
  render_web_cloud_init "$tmp_ci_web"
  bash -n "$tmp_ci_h100" && bash -n "$tmp_ci_ws" && bash -n "$tmp_ci_web"
  log "[2/5] Cloud-init scripts (H100 vLLM, Workspace + Hermes + nginx pool, Web VM) pass bash -n"

  # 3. Standalone Docker Compose config validation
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

  # 4. Live Hermes CLI -> OpenAI-compatible model endpoint proof (isolated HERMES_HOME)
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
      reply="$(HERMES_HOME="$tmp_hermes" "$hermes_bin" chat -Q --provider h100-cluster -m "$chosen_model" \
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

  # 5. Live page-serving dashboard proof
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
    init-key|bootstrap-workspace|provision|all|scale-h100|web|verify-local|teardown) ;;
    *) usage >&2; die "Unknown command: $CMD" ;;
  esac

  while [ $# -gt 0 ]; do
    case "$1" in
      --state-dir) STATE_DIR="$2"; shift 2 ;;
      --rg) AZURE_RESOURCE_GROUP="$2"; shift 2 ;;
      --location) AZURE_LOCATION="$2"; shift 2 ;;
      --sp-name) SP_NAME="$2"; shift 2 ;;
      --admin-user) ADMIN_USER="$2"; shift 2 ;;
      --repo-url) REPO_URL="$2"; shift 2 ;;
      --repo-branch) REPO_BRANCH="$2"; shift 2 ;;
      --workspace-sku) WORKSPACE_SKU="$2"; shift 2 ;;
      --h100-sku) H100_SKU="$2"; shift 2 ;;
      --h100-count) H100_COUNT="$2"; shift 2 ;;
      --spot) H100_SPOT="true"; shift ;;
      --model) MODEL_ID="$2"; shift 2 ;;
      --vllm-image) VLLM_IMAGE="$2"; shift 2 ;;
      --max-model-len) MAX_MODEL_LEN="$2"; shift 2 ;;
      --hf-token) HF_TOKEN="$2"; shift 2 ;;
      --with-web) WITH_WEB="true"; shift ;;
      --web-sku) WEB_SKU="$2"; shift 2 ;;
      --web-domain) WEB_DOMAIN="$2"; shift 2 ;;
      --model-domain) MODEL_DOMAIN="$2"; shift 2 ;;
      --allowed-cidr) ALLOWED_CIDR="$2"; shift 2 ;;
      --model-api) LOCAL_MODEL_API="$2"; shift 2 ;;
      --web-url) LOCAL_WEB_URL="$2"; shift 2 ;;
      --dry-run) DRY_RUN="true"; shift ;;
      -h|--help) usage; exit 0 ;;
      *) die "Unknown option: $1" ;;
    esac
  done

  [[ "$H100_COUNT" =~ ^[1-9][0-9]*$ ]] || die "--h100-count must be a positive integer (got: $H100_COUNT)"
  [[ "$MAX_MODEL_LEN" =~ ^[1-9][0-9]*$ ]] || die "--max-model-len must be a positive integer (got: $MAX_MODEL_LEN)"

  case "$CMD" in
    init-key) cmd_init_key ;;
    bootstrap-workspace) cmd_bootstrap_workspace ;;
    provision) cmd_provision ;;
    all) cmd_init_key; cmd_provision ;;
    scale-h100) cmd_scale_h100 ;;
    web) cmd_web ;;
    verify-local) cmd_verify_local ;;
    teardown) cmd_teardown ;;
  esac
fi
