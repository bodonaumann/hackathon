# Hackathon Azure Cloud Setup Guide (Plain-English Instructions)

This guide walks you step by step through setting up a brand-new Azure cloud account for the hackathon—from the admin login you receive at the start, all the way to H100 GPU servers running the AI model, Windows laptops running the Hermes app, and a web server hosting the live dashboard page.

Everything is automated by two scripts in this repository:
- `scripts/azure-hackathon-setup.sh` — sets up Azure (API key, VMs, GPUs, network, and web server).
- `scripts/setup-windows-hermes.ps1` — sets up each teammate's Windows laptop with the Hermes app.

---

## Big Picture: What Gets Created

When you finish, your Azure account will have four clean pieces working together:

```
  Windows Team Laptops (Hermes App)
          │
          │  Safe encrypted tunnel (or HTTPS)
          ▼
  1. Central Workspace VM  (vm-hackathon-workspace)
     • Holds the shared repository (/srv/hackathon)
     • Has Hermes CLI ready to use
     • Balances requests across all H100 GPU VMs
          │
          │  Private Azure network only (NOT open to the internet)
          ▼
  2. H100 GPU VM(s)  (vm-hackathon-h100-1, -2, ...)
     • Runs the AI model on NVIDIA H100 GPU(s) via vLLM
     • Protected by a shared model API key

  3. Web Page VM  (vm-hackathon-web)
     • Serves the hackathon web dashboard over HTTPS (ports 80/443)
     • Runs Postgres, Flowable, FastAPI, nginx, and automatic HTTPS (Caddy)
```

**Why this layout is safe and simple:**
- You only use the **Azure admin account** once (Step 1) to create a limited **Azure API key** (Service Principal) that can only touch one folder (`rg-hackathon`). Every VM is created with that limited key, not the admin login.
- The expensive **H100 GPU machines have no public IP address** and block internet traffic to port `8000`. Only the Workspace VM can talk to them privately.
- All passwords and keys are saved outside this git repo (in `~/.config/hackathon/azure-cloud/`), so they can never be committed by accident.

---

## Before You Start

On your Linux/macOS operator machine (or WSL on Windows), make sure you have:
1. **Azure CLI (`az`)** — install on Ubuntu/Debian with:
   ```bash
   curl -sL https://aka.ms/InstallAzureCLIDeb | sudo bash
   ```
2. **Python 3**, **`curl`**, and **`ssh-keygen`** (already installed on almost every Linux/macOS/WSL machine).
3. The **Azure admin login** given to you for the hackathon.

### Important: Check H100 GPU Quota First

Brand-new Azure accounts sometimes start with `0` H100 quota in certain regions. Check this right after logging in so you can pick a region that already has H100 capacity (commonly `westeurope`, `swedencentral`, or `eastus2`):

```bash
az login --use-device-code
az vm list-usage --location westeurope -o table | grep -iE 'ncads|h100|ncc'
```

Look for a non-zero `Limit` (each single-H100 VM uses 40 vCPUs). If `westeurope` shows `0`, check `swedencentral` or `eastus2`, and use that region with `--location` below.

---

## Step 1: Create the Azure API Key (Using the Admin Account)

You can create the Azure API key (called a **Service Principal** in Azure) either automatically with one CLI command (**Option 1A**) or by clicking through the Azure web portal (**Option 1B**). Both produce the exact same `~/.config/hackathon/azure-cloud/azure.env` file used in Step 2.

### Option 1A — Automatic via CLI (Fastest)

From the root of this repository, run:

```bash
bash scripts/azure-hackathon-setup.sh init-key \
  --rg rg-hackathon \
  --location westeurope
```

**What this does in plain English:**
1. Checks your admin `az login` and enables Azure VM & networking features.
2. Creates a dedicated Resource Group (`rg-hackathon`) to keep all hackathon machines in one tidy place.
3. Creates a limited **Azure API key** (Service Principal named `sp-hackathon-ops`) that only has permission inside `rg-hackathon`.
4. Generates a dedicated **SSH key** (`hackathon_ed25519`) for logging into the VMs.
5. Generates a random **Model API key** (`HACKATHON_LLM_API_KEY`) so only your team can talk to the AI model.
6. Saves all of these safely to `~/.config/hackathon/azure-cloud/azure.env` (readable only by you).
7. Tests the new API key immediately to confirm it works on its own.

Once this finishes, you do not need the admin login anymore. You can sign out of it:

```bash
az logout
```

### Option 1B — Create the Azure API Token via the Web Page (Azure Portal)

If you prefer using your browser (or have MFA/browser-only admin access), follow these steps on **[https://portal.azure.com](https://portal.azure.com)**:

1. **Sign in & copy your Subscription ID**
   - Go to [https://portal.azure.com](https://portal.azure.com) and sign in with the hackathon admin account.
   - In the top search bar, type **Subscriptions** and open it.
   - Click your hackathon subscription and copy the **Subscription ID** (you will need this as `AZURE_SUBSCRIPTION_ID`).
   - While inside the subscription, open **Settings -> Resource providers** in the left menu, search for `Microsoft.Compute` and `Microsoft.Network`, and click **Register** on each if its status is not already `Registered`.

2. **Create the Resource Group (`rg-hackathon`)**
   - In the top search bar, type **Resource groups** and open it.
   - Click **+ Create**.
   - Choose your **Subscription**, set **Resource group** to `rg-hackathon`, and choose your **Region** (e.g. `West Europe` or whichever region has H100 quota).
   - Click **Review + create**, then **Create**.

3. **Create the App Registration (the API identity)**
   - In the top search bar, type **Microsoft Entra ID** and open it.
   - In the left menu, click **Manage -> App registrations**, then click **+ New registration**.
   - **Name:** `sp-hackathon-ops`
   - **Supported account types:** leave as **Accounts in this organizational directory only (Single tenant)**.
   - **Redirect URI:** leave blank.
   - Click **Register**.
   - On the **Overview** page that opens, copy two values:
     - **Application (client) ID** -> this is `AZURE_CLIENT_ID`
     - **Directory (tenant) ID** -> this is `AZURE_TENANT_ID`

4. **Create the Client Secret (the actual API token)**
   - Still inside `sp-hackathon-ops`, click **Manage -> Certificates & secrets** in the left menu.
   - Select the **Client secrets** tab and click **+ New client secret**.
   - **Description:** `hackathon-key`
   - **Expires:** `30 days` (or `90 days`)
   - Click **Add**.
   - **Immediately copy the `Value` column** (not the `Secret ID` column—Azure hides the Value forever once you leave this page!). This is `AZURE_CLIENT_SECRET`.

5. **Give the API token permission on `rg-hackathon` only**
   - In the top search bar, go back to **Resource groups** and open **`rg-hackathon`**.
   - In the left menu, click **Access control (IAM)**.
   - Click **+ Add -> Add role assignment**.
   - Open the **Privileged administrator roles** tab (or search **Contributor**), select **Contributor**, and click **Next**.
   - Click **+ Select members**, search for `sp-hackathon-ops`, click it in the list, and click **Select**.
   - Click **Review + assign** (twice) to save.

6. **Save the token on your machine for Step 2**
   Replace the four `<...>` placeholders with the values you copied from the web portal and run:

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
   AZURE_LOCATION=westeurope
   HACKATHON_LLM_API_KEY=hk-$(python3 -c 'import secrets; print(secrets.token_hex(24))')
   SSH_KEY_PATH=$HOME/.config/hackathon/azure-cloud/hackathon_ed25519
   EOF
   chmod 600 ~/.config/hackathon/azure-cloud/azure.env
   ```

   You can now jump straight to **Step 2 (`provision`)**—you never need to log in as admin in the terminal.

> **Optional — HuggingFace Token (only if using a gated model):**
> Public models like `Qwen/Qwen3-32B-FP8` need no token. If you pick a gated model (e.g. Llama), go to [https://huggingface.co/settings/tokens](https://huggingface.co/settings/tokens), click **+ Create new token**, select **Read**, copy the `hf_...` token, and pass `--hf-token <hf_...>` in Step 2.

---

## Step 2: Spin Up the Workspace VM, H100 GPU VM(s), and Web VM

Now run `provision`. It logs into Azure **using only the API key from Step 1** and builds everything automatically:

```bash
bash scripts/azure-hackathon-setup.sh provision \
  --h100-count 1 \
  --h100-sku Standard_NC40ads_H100_v5 \
  --model Qwen/Qwen3-32B-FP8 \
  --with-web \
  --web-domain hackathon.yourdomain.com
```

*(If you want to preview every Azure command first without creating anything, add `--dry-run`.)*
*(If you prefer to run Step 1 and Step 2 together as one single command, replace `provision` with `all`.)*

**Useful options you can change:**
- **More GPUs:** change `--h100-count 1` to `2`, `3`, etc.
- **Different AI model:** change `--model` to any HuggingFace model supported by vLLM (add `--hf-token <token>` if the model is gated).
- **Confidential H100 VMs (hardware encrypted):** use `--h100-sku Standard_NCC40ads_H100_v5`.
- **Cheaper Spot H100 VMs:** add `--spot` (lower cost, though Azure can pause them if capacity gets tight).
- **No domain name for the web page yet:** simply leave out `--web-domain`; the page will be served on plain HTTP (`http://<WEB_IP>`).
- **Direct HTTPS for laptops (no SSH tunnel needed):** add `--model-domain llm.yourdomain.com` and point its DNS A-record to the Workspace VM IP.

**What happens on the machines after creation (takes ~5–10 minutes on first boot):**
- Each **H100 VM** installs NVIDIA drivers + Docker and starts `vllm` serving your chosen model on private port `8000`.
- The **Central Workspace VM** clones this repo into `/srv/hackathon`, installs `uv` and `hermes` CLI, connects Hermes to the local load balancer, and configures `nginx` to split traffic across all H100 VMs.
- The **Web VM** builds the dashboard site and starts the full Docker stack.
- A ready-to-share folder is created on your machine at `~/.config/hackathon/azure-cloud/team-handoff/`.

### Logging into the Central Workspace VM & Using Hermes CLI

```bash
# The exact SSH command is printed at the end of Step 2:
ssh -i ~/.config/hackathon/azure-cloud/hackathon_ed25519 hackathon@<WORKSPACE_PUBLIC_IP>

# Inside the Workspace VM:
cd /srv/hackathon
hermes chat
```

### Adding More H100 Machines Later

Need more GPU power mid-hackathon? Run one command—it spins up extra H100 VMs and updates the Workspace load balancer automatically. **Team members do not have to change anything on their laptops:**

```bash
bash scripts/azure-hackathon-setup.sh scale-h100 --h100-count 3
```

---

## Step 3: Set Up Each Team Member's Windows Laptop (Hermes App)

Send each teammate two things securely (for example via encrypted chat or USB—never put them in git):
1. The folder `~/.config/hackathon/azure-cloud/team-handoff/` (contains `connect-windows.ps1` and `setup-windows-hermes.ps1`).
2. The SSH key file `~/.config/hackathon/azure-cloud/hackathon_ed25519` *(not needed if you used `--model-domain`)*.

**On each Windows laptop (open PowerShell):**

1. Save `hackathon_ed25519` into `%USERPROFILE%\.ssh\hackathon_ed25519` (for example `C:\Users\<Name>\.ssh\hackathon_ed25519`).
2. Open PowerShell inside the `team-handoff` folder and run:
   ```powershell
   powershell -ExecutionPolicy Bypass -File .\connect-windows.ps1
   ```
   *(Or run `scripts\setup-windows-hermes.ps1` directly with `-WorkspaceHost`, `-ModelId`, and `-ApiKey`.)*

**What this does automatically on Windows:**
- Installs `uv` and `hermes-agent` if they are not already installed.
- Writes `%USERPROFILE%\.hermes\config.yaml` and `%USERPROFILE%\.hermes\.env` (locked so only that Windows user can read the key).
- Starts an encrypted SSH tunnel in the background (`127.0.0.1:8000` on the laptop -> Workspace VM -> private H100 GPU pool).
- Tests `/v1/models` to confirm the laptop can reach the H100 model.
- Opens the Hermes App!

**How to open Hermes on Windows any time later:**
1. If you rebooted your laptop, restart the tunnel first:
   ```powershell
   powershell -ExecutionPolicy Bypass -File "$env:USERPROFILE\.hermes\start-hackathon-tunnel.ps1" -Background
   ```
2. Launch Hermes in whichever mode you like:
   - **Hermes Web App (easiest & fastest):** `hermes dashboard` (opens `http://127.0.0.1:9119` in your browser)
   - **Hermes Desktop App (native window, needs Node.js):** `hermes desktop` (or `hermes gui`)
   - **Hermes Terminal CLI:** `hermes chat`

---

## Step 4: Set Up the VM That Serves the Web Page

The hackathon page runs four Docker containers (`postgres`, `flowable`, FastAPI `api`, and `nginx` serving the built dashboard) plus `caddy` (from `docker/docker-compose.standalone.yml`) for automatic HTTPS certificates.

You have **two ways** to set it up:

### Way A — Automatic (Recommended, 1 Command)

If you already passed `--with-web` in Step 2, your Web VM is already running!
If you skipped it and want to create the Web VM now (using the Azure API key from Step 1):

```bash
bash scripts/azure-hackathon-setup.sh web \
  --web-sku Standard_D2s_v5 \
  --web-domain hackathon.yourdomain.com
```

Then go to your DNS provider and create an **A record**:
- **Host:** `hackathon.yourdomain.com`
- **Value:** `<WEB_PUBLIC_IP>` (printed by the script)

Wait 1–2 minutes for DNS to update, then open `https://hackathon.yourdomain.com`. Caddy fetches a free Let's Encrypt HTTPS certificate automatically.

### Way B — Manual Setup on Any Fresh Ubuntu 24.04 VM

If you prefer to set up the web server by hand on any Ubuntu 24.04 VM (Azure or anywhere else):

1. **Create a small Linux VM** (2 vCPU, 8 GB RAM, 64 GB disk—e.g. `Standard_D2s_v5`) and open firewall ports **80** (HTTP) and **443** (HTTPS) to the internet, plus port **22** (SSH) to your own IP.
2. **SSH into the VM and install Docker + `uv`:**
   ```bash
   curl -fsSL https://get.docker.com | sudo sh
   sudo usermod -aG docker "$USER"
   curl -LsSf https://astral.sh/uv/install.sh | sh
   # Log out and back in once so docker group permissions take effect
   ```
3. **Download this repo and build the static web page:**
   ```bash
   git clone https://github.com/bodonaumann/hackathon.git /srv/hackathon
   cd /srv/hackathon
   uv sync
   uv run python scripts/build_site.py
   ```
4. **Create the secret configuration file (`/etc/hackathon/demo.env`):**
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
   # Put your domain name here for automatic HTTPS, or ':80' if using only an IP address:
   WEB_SITE_ADDRESS=hackathon.yourdomain.com
   EOF
   sudo chmod 600 /etc/hackathon/demo.env
   ```
5. **Start the web page stack:**
   ```bash
   cd /srv/hackathon
   docker compose \
     -f docker/docker-compose.dashboard.yml \
     -f docker/docker-compose.standalone.yml \
     --env-file /etc/hackathon/demo.env \
     up -d --build
   ```
6. **Check that the page is healthy** (first boot takes ~45 seconds while Flowable starts):
   ```bash
   curl -fsS https://hackathon.yourdomain.com/healthz
   # Expected: ok

   curl -fsS https://hackathon.yourdomain.com/api/health
   # Expected: {"status":"ok","db":"ok","flowable":"ok",...}
   ```
7. **How to publish updates later when your team pushes new code:**
   ```bash
   cd /srv/hackathon
   git pull
   uv run python scripts/build_site.py
   docker compose \
     -f docker/docker-compose.dashboard.yml \
     -f docker/docker-compose.standalone.yml \
     --env-file /etc/hackathon/demo.env \
     up -d --build
   ```

---

## Step 5: Test Everything on the Repository Machine (Before Hackathon Day)

You can verify that the workspace repo, cloud-init scripts, standalone Web Docker config, live Hermes CLI -> AI model connection, and live dashboard all work right now on the repository machine:

```bash
bash scripts/azure-hackathon-setup.sh verify-local
```

You can also run the automated test suite (which tests the entire `init-key` -> `provision` -> `scale-h100` -> `teardown` Azure flow safely using a mock `az` CLI):

```bash
uv run pytest tests/test_azure_hackathon_setup.py
```

---

## Step 6: Clean Up After the Hackathon (Stop Billing!)

H100 GPUs are expensive if left running. When the hackathon finishes, delete the entire Resource Group (every VM, GPU, disk, and IP) with one command:

```bash
bash scripts/azure-hackathon-setup.sh teardown
```

---

## Quick Troubleshooting

- **Azure says "QuotaExceeded" when creating an H100 VM:**
  Your subscription does not have H100 vCPUs enabled in that region yet. Try `--location swedencentral` or `--location eastus2`, or ask the Azure admin to approve `Standard NCads H100 v5 Family` vCPU quota in Azure Portal -> Quotas.
- **Hermes cannot connect right after `provision` finishes:**
  The H100 VM needs ~5–10 minutes on first boot to install NVIDIA drivers and download the model weights. Check progress from the Workspace VM:
  ```bash
  ssh -i ~/.config/hackathon/azure-cloud/hackathon_ed25519 hackathon@<H100_PRIVATE_IP> \
    'sudo tail -n 40 /var/log/cloud-init-output.log; sudo docker logs --tail 20 hackathon-vllm'
  ```
- **Windows says "running scripts is disabled on this system":**
  Run with `-ExecutionPolicy Bypass`:
  `powershell -ExecutionPolicy Bypass -File .\connect-windows.ps1`
- **Web page HTTPS shows a certificate error:**
  Make sure your DNS A-record points to `<WEB_PUBLIC_IP>` and ports `80` and `443` are open in Azure NSG `nsg-web`. Check Caddy logs on the Web VM with `docker compose -f docker/docker-compose.dashboard.yml -f docker/docker-compose.standalone.yml logs caddy`.
