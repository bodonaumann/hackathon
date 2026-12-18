# Hackathon Azure Cloud Setup Guide (Plain-English Instructions)

This guide walks you step by step through setting up a brand-new Azure cloud account for the hackathon using a **Workspace-VM-first operator flow**:

1. **Create a scoped Azure API key** (via CLI or the Azure web portal).
2. **Create the 3 Workspace VMs** (`bootstrap-workspace`) using that key—`vm-hackathon-workspace-1` and `vm-hackathon-workspace-2` are your team/operator workspaces, and `vm-hackathon-workspace-3` is the dedicated Hermes Agent workspace wired to the signed-in dashboard prompt. Every workspace VM comes with `/srv/hackathon` + `hermes` CLI pre-configured for **`vlm-gate`**.
3. **SSH into `vm-hackathon-workspace-1` and run `scripts/operator.sh`** to spin up/pause `vlm-gate`-fronted VLM GPU VMs, launch and redeploy the **3 Demo Machines** (`vm-hackathon-demo-1..3`), check live health, and build the Windows handoff bundle for your team.

Three scripts in this repository automate the entire lifecycle:
- `scripts/azure-hackathon-setup.sh` — laptop bootstrap (`init-key`, `bootstrap-workspace`, plus one-shot `provision` fallback).
- `scripts/operator.sh` — Workspace-1 operator CLI (`status`, `foundry-up`, `h100-up`, `h100-stop`, `h100-start`, `demo-up`, `demo-deploy`, `team-bundle`, `teardown`).
- `scripts/setup-windows-hermes.ps1` — Windows laptop installer for the Hermes app + CLI connected to `vlm-gate`.

---

## Big Picture: What Gets Created

```
  Your Laptop (once)
     │  Step 1: create scoped Azure API key
     │  Step 2: bootstrap-workspace (creates 3 Workspace VMs, each with GitHub repo + Hermes CLI -> vlm-gate)
     ▼
  3 Workspace VMs  (vm-hackathon-workspace-1, -2, -3)
     • Workspace 1 (PRIMARY OPERATOR BASE): /srv/hackathon, az CLI, Hermes CLI, nginx VLM Gate pool (:8787), scoped SP key (0600)
     • Workspace 2 (TEAM WORKSPACE):        /srv/hackathon, Hermes CLI wired to Workspace-1 VLM Gate pool
     • Workspace 3 (AGENT WORKSPACE):       /srv/hackathon, Hermes CLI + hackathon-workspace-agent (:8790 VNet-only)
                                            serving signed-in dashboard Hermes Agent workspace requests
     │
     ├──▶ VLM GPU VM(s)  (vm-hackathon-h100-1, -2, ... — NO public IP, fronted by vlm-gate)
     │       • Runs vLLM strictly on loopback 127.0.0.1:8000
     │       • Runs scripts/vlm_gate.py (:11435) + hackathon.server.vlm_gate node-bridge (:8787 VNet-only)
     │
     └──▶ 3 Demo Machines  (vm-hackathon-demo-1, -2, -3 — ports 80/443 public, SSH VNet-only)
             • Serve independent demo dashboards (Caddy -> nginx -> API + vlm-relay -> Flowable + Postgres 17 + pgAdmin + Inspector)
             • Signed-in VLM Gate tab shows live GPU & vlm-gate telemetry + interactive VLM & Hermes Workspace-3 prompt

  Windows Team Laptops (Hermes App)
     • Connect via encrypted SSH tunnel -> Workspace-1 VLM Gate pool (:8787/api/vlm/v1) -> private VLM GPU pool
```

**Why running operator scripts from the Workspace VM is better:**
- You only touch your laptop once (to create the token and the Workspace VM). After that, everything runs directly on Azure inside `tmux`—closing your laptop will never break a long H100 setup or deploy.
- The Workspace VM sits inside the **private Azure VNet (`10.42.1.0/24`)**, so `operator.sh` can probe H100 `vllm` endpoints directly, update local `nginx` immediately, and deploy updates to the Web VM over private SSH—with zero GPU ports exposed to the internet.
- The Azure API key (Service Principal) is scoped **only** to Resource Group `rg-hackathon`, is **never** put inside VM cloud-init metadata, and is copied over SSH (`chmod 600`) outside git.

---

## Before You Start

On your laptop (Linux, macOS, or Windows WSL):
1. **Azure CLI (`az`)** — install on Ubuntu/Debian with:
   ```bash
   curl -sL https://aka.ms/InstallAzureCLIDeb | sudo bash
   ```
2. **Python 3**, **`curl`**, **`ssh` / `scp`**, and **`ssh-keygen`**.
3. The **Azure admin account** provided for the hackathon.

### Check H100 GPU Quota Early

New Azure subscriptions sometimes start with `0` H100 quota (or `locationineligible` restrictions) in certain regions. Check which region already has H100 capacity (commonly `eastus2`, `centralus`, `swedencentral`, or `westeurope`):

```bash
az login --use-device-code
az vm list-usage --location eastus2 -o table | grep -iE 'ncads|h100|ncc|dsv6'
```

Each single-H100 VM needs `40` vCPUs. Pick a region with a non-zero `Limit` for `--location` below.

---

## Step 1: Create the Azure API Key (Using the Admin Account)

Create the scoped Azure API key (Service Principal) either via **Option 1A (CLI)** or **Option 1B (Azure Portal web page)**. Both produce `~/.config/hackathon/azure-cloud/azure.env`.

### Option 1A — Automatic via CLI (Fastest)

From the root of this repository on your laptop:

```bash
bash scripts/azure-hackathon-setup.sh init-key \
  --rg rg-hackathon \
  --location eastus2
```

This creates Resource Group `rg-hackathon`, creates the RG-scoped Service Principal (`sp-hackathon-ops`), generates a dedicated SSH key (`hackathon_ed25519`) and random model key (`HACKATHON_LLM_API_KEY`), writes `~/.config/hackathon/azure-cloud/azure.env` (`chmod 600`), and verifies the key works.

You can now sign out of the admin account:

```bash
az logout
```

### Option 1B — Create the Azure API Token via the Web Page (Azure Portal)

If you prefer using your browser (or have MFA/browser-only admin access), follow these steps on **[https://portal.azure.com](https://portal.azure.com)**:

1. **Sign in & copy your Subscription ID**
   - Open [https://portal.azure.com](https://portal.azure.com) and sign in with the hackathon admin account.
   - Search **Subscriptions** in the top bar -> click your hackathon subscription -> copy **Subscription ID** (`AZURE_SUBSCRIPTION_ID`).
   - In the left menu of the subscription, open **Settings -> Resource providers**, search `Microsoft.Compute` and `Microsoft.Network`, and click **Register** on each if not already `Registered`.

2. **Create the Resource Group (`rg-hackathon`)**
   - Search **Resource groups** -> click **+ Create**.
   - Select your **Subscription**, set **Resource group** to `rg-hackathon`, choose your **Region** (e.g. `West Europe`), click **Review + create** -> **Create**.

3. **Create the App Registration (the API identity)**
   - Search **Microsoft Entra ID** -> open it.
   - Left menu: **Manage -> App registrations** -> click **+ New registration**.
   - **Name:** `sp-hackathon-ops`
   - **Supported account types:** **Accounts in this organizational directory only (Single tenant)**
   - **Redirect URI:** leave blank -> click **Register**.
   - On the **Overview** page, copy:
     - **Application (client) ID** -> `AZURE_CLIENT_ID`
     - **Directory (tenant) ID** -> `AZURE_TENANT_ID`

4. **Create the Client Secret (the actual API token)**
   - Still inside `sp-hackathon-ops`, click **Manage -> Certificates & secrets** -> **Client secrets** tab -> **+ New client secret**.
   - **Description:** `hackathon-key`, **Expires:** `30 days` (or `90 days`) -> click **Add**.
   - **Immediately copy the `Value` column** (NOT the `Secret ID` column—Azure hides `Value` once you leave this page!). This is `AZURE_CLIENT_SECRET`.

5. **Give the API token permission on `rg-hackathon` only**
   - Go back to **Resource groups** -> open **`rg-hackathon`**.
   - Left menu: **Access control (IAM)** -> **+ Add -> Add role assignment**.
   - Select **Contributor** (under **Privileged administrator roles**) -> click **Next**.
   - Click **+ Select members**, search `sp-hackathon-ops`, select it -> click **Review + assign** twice.

6. **Save the token on your laptop**
   Replace the four `<...>` values with what you copied from Azure Portal:

   ```bash
   mkdir -p ~/.config/hackathon/azure-cloud
   chmod 700 ~/.config/hackathon/azure-cloud
   ssh-keygen -q -t ed25519 -N "" -C "hackathon-azure-ops" -f ~/.config/hackathon/azure-cloud/hackathon_ed25519

   cat > ~/.config/hackathon/azure-cloud/azure.env <<EOF
   AZURE_TENANT_ID=<Directory-tenant-ID>
   AZURE_SUBSCRIPTION_ID=<Subscription-ID>
   AZURE_CLIENT_ID=<Application-client-ID>
   AZURE_CLIENT_SECRET=<Client-secret-Value>
   AZURE_RESOURCE_GROUP=rg-hackathon
   AZURE_LOCATION=eastus2
   HACKATHON_LLM_API_KEY=hk-$(python3 -c 'import secrets; print(secrets.token_hex(24))')
   SSH_KEY_PATH=$HOME/.config/hackathon/azure-cloud/hackathon_ed25519
   EOF
   chmod 600 ~/.config/hackathon/azure-cloud/azure.env
   ```

> **Optional — HuggingFace Token (only if using a gated model):**
> Public models like `Qwen/Qwen3-32B-FP8` need no token. For gated models (e.g. Llama), go to [https://huggingface.co/settings/tokens](https://huggingface.co/settings/tokens) -> **+ Create new token** -> **Read**, copy `hf_...`, and pass `--hf-token <hf_...>` to `operator.sh h100-up`.

---

## Step 2: Create the Central Workspace VM Base (From Your Laptop)

Using **only** the API key from Step 1, spin up the Workspace VM alone (fast, cheap, no GPUs yet):

```bash
bash scripts/azure-hackathon-setup.sh bootstrap-workspace
```

*(Preview without touching Azure: add `--dry-run`. Want a direct HTTPS domain for Windows laptops later instead of an SSH tunnel? Add `--model-domain llm.yourdomain.com`.)*

**What this does:**
1. Creates the private Azure VNet (`10.42.0.0/16`) and tight firewall rules (NSGs).
2. Creates `vm-hackathon-workspace` (`Standard_D4s_v6`) with Azure CLI (`az`), `uv`, Python 3.12, `git`, `nginx`, `tmux`, `/srv/hackathon`, and `hermes` CLI pre-installed.
3. Waits for SSH and copies your scoped `azure.env` + SSH keypair (`chmod 600`) securely onto the Workspace VM via `scp` (never through cloud-init metadata).

Now SSH into the Workspace VM—**this is your operator control center for the rest of the hackathon:**

```bash
ssh -i ~/.config/hackathon/azure-cloud/hackathon_ed25519 hackathon@<WORKSPACE_PUBLIC_IP>
cd /srv/hackathon
```

*(Tip: run `tmux` inside the Workspace VM so long GPU startups keep running even if your laptop sleeps.)*

---

## Step 3: Run Operator Scripts FROM the Workspace VM (`scripts/operator.sh`)

All commands below run **inside `vm-hackathon-workspace`** in `/srv/hackathon` (every command also supports `--dry-run`):

### 3.1 Check current status

```bash
bash scripts/operator.sh status
```

Shows every Azure VM, power state, direct private-VNet H100 `/v1/models` health, local `nginx` pool health, Hermes CLI version, and Web VM health.

### 3.2 Spin up (or scale) H100 GPU VM(s)

```bash
bash scripts/operator.sh h100-up \
  --count 1 \
  --sku Standard_NCC40ads_H100_v5 \
  --model Qwen/Qwen3-32B-FP8
```

- **Need more GPUs later?** Re-run with `--count 2` or `--count 3`—it adds the extra H100s and hot-reloads local `nginx` automatically (zero laptop changes needed).
- **Non-confidential H100 (where `NCads` quota exists):** `--sku Standard_NC40ads_H100_v5`.
- **Cheaper Spot GPUs:** add `--spot`.
- **What `h100-up` does automatically:** creates private-only H100 VM(s) (no public IP, port `8000` blocked from internet), updates `/etc/nginx/conf.d/hackathon-vllm.conf` + reloads `nginx`, updates `~/.hermes/config.yaml`, waits until vLLM `/v1/models` answers `200 OK` over the private VNet, runs a `hermes chat -Q` smoke check, and refreshes the Windows team bundle!

### 3.3 Save Money Overnight: Pause & Resume H100 GPUs

```bash
# Pause H100s overnight (stops GPU billing immediately, keeps downloaded model weights on disk):
bash scripts/operator.sh h100-stop

# Resume H100s in the morning (~60 seconds, no model re-download):
bash scripts/operator.sh h100-start
```

### 3.4 Launch & Redeploy the 3 Demo Machines

```bash
# First time — create the 3 Demo VMs serving independent dashboard instances:
bash scripts/operator.sh demo-up --count 3 --domains demo1.yourdomain.com,demo2.yourdomain.com,demo3.yourdomain.com
# (Leave out --domains to serve plain HTTP on each Demo VM's public IP.)

# Any time your team pushes new commits — redeploy all 3 Demo VMs in 1 command over private VNet SSH:
bash scripts/operator.sh demo-deploy
```

If you used `--domain`, create a DNS **A record** pointing `hackathon.yourdomain.com` -> `<WEB_PUBLIC_IP>` (printed by `web-up`). Caddy automatically gets a free Let's Encrypt HTTPS certificate.

### 3.5 Generate the Windows Team Handoff Bundle

```bash
bash scripts/operator.sh team-bundle
```

Writes `~/.config/hackathon/azure-cloud/team-handoff/` (`endpoints.json`, `connect-windows.ps1`, `setup-windows-hermes.ps1`, mode `0600`) and prints the exact `scp` command for teammates.

### 3.6 Clean Up When Done

```bash
# Option A: Delete H100 GPUs + Web VM, keep the cheap Workspace VM:
bash scripts/operator.sh teardown --keep-workspace

# Option B: Delete EVERYTHING in rg-hackathon (stops all Azure billing):
bash scripts/operator.sh teardown
```

---

## Step 4: Set Up Each Team Member's Windows Laptop (Hermes App)

Give each teammate `~/.config/hackathon/azure-cloud/hackathon_ed25519` securely (never commit to git). On their **Windows laptop (PowerShell)**:

1. Save `hackathon_ed25519` into `%USERPROFILE%\.ssh\hackathon_ed25519`.
2. Download the handoff folder from the Workspace VM:
   ```powershell
   scp -r -i "$env:USERPROFILE\.ssh\hackathon_ed25519" hackathon@<WORKSPACE_PUBLIC_IP>:~/.config/hackathon/azure-cloud/team-handoff .
   ```
3. Run the setup script:
   ```powershell
   powershell -ExecutionPolicy Bypass -File .\team-handoff\connect-windows.ps1
   ```

This installs `uv` + `hermes-agent`, writes `%USERPROFILE%\.hermes\config.yaml` and `.env` (locked to that Windows user), opens the encrypted SSH tunnel (`127.0.0.1:8000` -> Workspace VM -> private H100 pool), checks `/v1/models`, and launches Hermes!

**Launching Hermes on Windows later:**
- Restart tunnel after reboot: `powershell -ExecutionPolicy Bypass -File "$env:USERPROFILE\.hermes\start-hackathon-tunnel.ps1" -Background`
- **Hermes Web App (fastest):** `hermes dashboard` (`http://127.0.0.1:9119`)
- **Hermes Desktop App (Electron GUI, requires Node.js):** `hermes desktop` (or `hermes gui`)
- **Hermes CLI:** `hermes chat`

---

## Step 5: Manual Web VM Setup (Alternative to `operator.sh web-up`)

If you ever want to set up the dashboard web server by hand on any clean Ubuntu 24.04 VM:

1. Create a small VM (e.g. `Standard_D2s_v6`, 2 vCPU / 8 GB RAM / 64 GB disk) with ports **80** and **443** open to the internet and **22** restricted to your IP/VNet.
2. Install Docker + Compose plugin + `uv`:
   ```bash
   curl -fsSL https://get.docker.com | sudo sh
   sudo usermod -aG docker "$USER"
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```
3. Clone repo & build the static dashboard bundle:
   ```bash
   git clone https://github.com/bodonaumann/hackathon.git /srv/hackathon
   cd /srv/hackathon
   uv sync
   uv run python scripts/build_site.py
   ```
4. Create `/etc/hackathon/demo.env` (`chmod 600`):
   ```bash
   sudo mkdir -p /etc/hackathon
   sudo tee /etc/hackathon/demo.env >/dev/null <<EOF
   POSTGRES_DB=hackathon
   POSTGRES_USER=hackathon
   POSTGRES_PASSWORD=$(python3 -c 'import secrets; print(secrets.token_hex(24))')
   FLOWABLE_USER=rest-admin
   FLOWABLE_PASSWORD=$(python3 -c 'import secrets; print(secrets.token_hex(24))')
   INGEST_TOKEN=$(python3 -c 'import secrets; print(secrets.token_hex(24))')
   INTERNAL_BPMN_TOKEN=$(python3 -c 'import secrets; print(secrets.token_hex(24))')
   ADMIN_TOKEN=$(python3 -c 'import secrets; print(secrets.token_hex(24))')
   DEMO_GENERATOR_ENABLED=true
   WEB_SITE_ADDRESS=hackathon.yourdomain.com
   EOF
   sudo chmod 600 /etc/hackathon/demo.env
   ```
   *(Set `WEB_SITE_ADDRESS=:80` if using only an IP address without HTTPS.)*
5. Start the stack and verify:
   ```bash
   docker compose \
     -f docker/docker-compose.dashboard.yml \
     -f docker/docker-compose.standalone.yml \
     --env-file /etc/hackathon/demo.env \
     up -d --build

   curl -fsS https://hackathon.yourdomain.com/healthz
   curl -fsS https://hackathon.yourdomain.com/api/health
   ```

---

## Step 6: Local Verification on the Repository Machine & Troubleshooting

Prove the workspace repo, cloud-init scripts, standalone Compose overlay, live Hermes CLI -> model connection, and live dashboard health right on the repository machine (no Azure login required):

```bash
bash scripts/operator.sh status --local
uv run pytest tests/test_azure_hackathon_setup.py
```

**Common issues & quick fixes:**
- **`QuotaExceeded` on H100:** Check `az vm list-usage --location <region>` and pick a region with `Standard NCads H100 v5 Family` quota (or request quota in Azure Portal -> Quotas).
- **H100 takes 5–10 min on first boot:** First boot installs NVIDIA drivers and downloads model weights. Check from Workspace VM:
  `ssh -i ~/.config/hackathon/azure-cloud/hackathon_ed25519 hackathon@<H100_PRIVATE_IP> 'sudo tail -n 30 /var/log/cloud-init-output.log; sudo docker logs --tail 20 hackathon-vllm'`
- **Windows blocks `.ps1` execution:** Always pass `-ExecutionPolicy Bypass` to `powershell`.
- **HTTPS certificate error on Web VM:** Confirm your DNS A-record points to `<WEB_PUBLIC_IP>` and ports `80`/`443` are open in `nsg-web`.
