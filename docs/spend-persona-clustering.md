# Spend Persona Clustering: Executive Summary & Visual Flow

> **Scope:** Plain-language executive summary, 1-minute senior-management speaker notes, and simplified Rule-of-7 visual walkthrough of customer clustering and segmentation.
>
> **Companion documents:**
> - [`docs/architecture.md`](./architecture.md) — Full technical architecture and deployment stack.
> - [`SPEC.md`](../SPEC.md) — Normative formulas, 3-axis taxonomy, and acceptance bars.
> - [`README.md`](../README.md) — Setup, CLI commands, and dashboard screenshots.

---

## 1. Executive Summary: How We Group Customers by Spending Habits

### The Goal in One Sentence
Group cardholders by **how they actually shop in real life**—rather than by rigid CHF spending cutoffs or contract labels—so marketing and risk teams can take the right action for every customer.

### How Our Approach Works (Plain English)

```mermaid
flowchart LR
    S1["1. Track Real Habits"] --> S2["2. Filter Out Noise"]
    S2 --> S3["3. Find Natural Groups"]
    S3 --> S4["4. Apply Business Guardrails"]
    S4 --> S5["5. Deliver 5 Clear Personas"]

    style S3 fill:#1e3a5f,stroke:#60a5fa,stroke-width:2px,color:#ffffff
    style S5 fill:#2d2250,stroke:#a78bfa,stroke-width:2px,color:#ffffff
```

1. **Look at Real Behavior, Not Paperwork:** We look at 20 everyday habits—such as grocery vs. travel share, online subscriptions, mobile wallet (TWINT) payments, and foreign currency use—ignoring static contract tiers or credit limits ([`extract.py`](../src/hackathon/features/extract.py)).
2. **Filter Out One-Off Spikes:** A single big purchase (like furniture or a once-a-year holiday) is automatically cushioned so it does not mislabel an everyday customer, and missing or duplicate data columns are cleaned up automatically.
3. **Let Data Reveal Natural Groups (75%):** Instead of forcing fixed CHF brackets, the AI automatically discovers how many natural customer groups exist in the portfolio.
4. **Anchor with Banking Guardrails (25%):** We blend those discovered groups with clear banking profiles. Built-in safety checks ensure the system never invents a group (like International Travelers) if the data does not actually show that behavior.
5. **Flag Unusual Accounts Automatically:** Customers whose habits do not fit any normal pattern are flagged for review rather than forced blindly into the wrong bucket.

### The 5 Customer Spending Personas

| Persona | Who They Are | Clear Next Action |
| :--- | :--- | :--- |
| **Everyday Domestic** | Regular local groceries, dining, and TWINT users | Keep top-of-wallet with everyday cashback |
| **Affluent Travel & FX** | Frequent flyers, hotel guests, and foreign spenders | Upgrade to premium travel and FX packages |
| **Digital & E-Commerce** | Heavy online shoppers and subscription users | Promote digital wallets and online card perks |
| **Commercial / Business** | Weekday business services and larger purchases | Offer SME / corporate cards and expense tools |
| **Low-Activity / Dormant** | Rarely using their card across billing cycles | Trigger early win-back offer before they cancel |

### Why This Matters to Senior Management

- **Works Anywhere Without Rebuilding:** Because it compares habits and shares instead of fixed CHF thresholds, it adapts automatically to new portfolios and economic shifts.
- **Spots Hidden Risk Early:** By separating *how people shop* from *how they pay*, we immediately spot wealthy travelers who quietly start carrying debt.
- **No "Black Box" Decisions:** Every customer assignment comes with a confidence score and the top three plain-English reasons behind it ([`classifier.py`](../src/hackathon/model/classifier.py)).

---

## 2. 1-Minute Speaker Notes for Senior Management

> [!TIP]
> **Pacing Guide:** ~143 words total (~60 seconds at a calm executive pace of 140 words/minute). Pause briefly at each timestamp marker.

- **0:00 – 0:15 | The Problem & Goal**
  *"Traditional card segments rely on rigid spending cutoffs or contract types—which miss how people actually use their cards today. Our goal was to group customers by their real everyday shopping habits."*

- **0:15 – 0:35 | How It Works**
  *"Instead of guessing fixed rules, our model looks at twenty real behaviors—like groceries, travel, online subscriptions, and mobile wallet use. It filters out one-off big purchases, lets AI discover natural customer clusters, and applies banking guardrails so results stay stable month to month and never invent false groups."*

- **0:35 – 0:50 | The 5 Personas & Actionability**
  *"That gives us five clear customer personas—Everyday Domestic shoppers, Affluent Travelers, Digital Shoppers, Business Spenders, and Dormant accounts—each tied directly to a clear action, from travel card upgrades to early win-back offers."*

- **0:50 – 1:00 | Why Leadership Can Trust It**
  *"Best of all, it works on new portfolios without manual tuning, separates lifestyle from credit risk to catch hidden stress early, and explains every customer placement in plain English."*

---

## 3. End-to-End Visual Flow (Rule of 7)

> [!IMPORTANT]
> Dashboard `"AI Clustering (6)"` is hybrid: **Step 4** runs true unsupervised GMM clustering, while **Step 5** runs soft probability formulas. **Step 6** runs fixed `if/else` rules.

### The 7-Step Big Picture

```mermaid
flowchart LR
    S1["1. Clean Raw Card Data"] --> S2["2. Extract 5 Signal Groups"]
    S2 --> S3["3. Auto-Scale & Weight Signals"]
    S3 --> S4["4. Cluster Spend Personas (GMM)"]
    S3 --> S5["5. Score Risk, Trend & Segment"]
    S1 --> S6["6. Run 5-Rule Waterfall"]
    S4 & S5 & S6 --> S7["7. Render 2D Map & UI"]

    style S4 fill:#1e3a5f,stroke:#60a5fa,stroke-width:2px,color:#ffffff
    style S5 fill:#2d2250,stroke:#a78bfa,stroke-width:2px,color:#ffffff
    style S6 fill:#3b2a1a,stroke:#fbbf24,stroke-width:2px,color:#ffffff
```

### Step 1 / 7 — Clean Raw Card Data

```mermaid
flowchart LR
    A["7 Swiss Card Tables"] --> B["Fix Dates & Currency"]
    B --> C["Align Billing Cycles"]
    C --> D["Strip Whale Spikes"]
```

- Reads batch files or live stream
- Converts Rappen into CHF automatically
- Removes bad codes and extreme spikes
- Source: [`src/hackathon/contract/loader.py`](../src/hackathon/contract/loader.py)

### Step 2 / 7 — Extract 5 Signal Groups

```mermaid
flowchart LR
    H["Clean Account History"] --> B1["1. Payment Discipline (8)"]
    H --> B2["2. Credit Stress (8)"]
    H --> B3["3. Spend Mix (17)"]
    H --> B4["4. Channels & FX (8)"]
    H --> B5["5. Spend Trajectory (6)"]
```

- Builds 47 behavior ratios per account
- Uses shares and ranks, not CHF
- Transfers cleanly across different bank datasets
- Source: [`src/hackathon/features/extract.py`](../src/hackathon/features/extract.py)

### Step 3 / 7 — Auto-Scale & Weight Signals

```mermaid
flowchart LR
    A["47 Behavior Signals"] --> B["Drop Empty Columns"]
    B --> C["Clip Outliers (-3.5..+3.5)"]
    C --> D["Shrink Duplicate Signals"]
    D --> E["Balanced Signal Matrix"]
```

- Median scaling blocks extreme outlier skew
- Near-duplicate columns share weight fairly
- All 5 groups get equal voice
- Source: [`src/hackathon/model/classifier.py`](../src/hackathon/model/classifier.py)

### Step 4 / 7 — Cluster Spend Personas (True ML Clustering)

```mermaid
flowchart LR
    A["Spend & FX Signals"] --> B["Fit 2..7 GMM Clusters"]
    B --> C["Pick Best Fit (BIC)"]
    C --> D["Match 5 Persona Templates"]
    D --> E["75% Cluster + 25% Template"]
    E --> F["5 Spend Personas + Outliers"]
```

- Only step using unsupervised ML clustering
- Auto-selects cluster count via BIC score
- Flags rare anomalies using density score
- Drops unsupported personas when columns missing
- Source: [`src/hackathon/model/classifier.py`](../src/hackathon/model/classifier.py)

### Step 5 / 7 — Score Risk, Trend & Primary Segment

```mermaid
flowchart LR
    M["Balanced Signal Matrix"] --> P["Score 5 Payment Classes"]
    M --> T["Score 4 Trend Classes"]
    P & T & M --> S["Score 6 Primary Segments"]
    S --> O["Top Segment + Secondary Tags"]
```

- Uses soft probability formulas, not clustering
- Late or revolving accounts become Revolver
- Dropping spenders route to Declining Activity
- Healthy spenders split by top category
- Source: [`src/hackathon/model/classifier.py`](../src/hackathon/model/classifier.py)

### Step 6 / 7 — Run 5-Rule Waterfall (Hard Baseline)

```mermaid
flowchart LR
    R1["1. High-Value (>= 1k CHF)?"] -->|"No"| R2["2. Travel (>= 50% Share)?"]
    R2 -->|"No"| R3["3. Shopper (>= 6 Swipes)?"]
    R3 -->|"No"| R4["4. Declining (-30% or 90d)?"]
    R4 -->|"No"| R5["5. Fallback: Others"]
```

- Fixed `if/else` SQL thresholds, zero ML
- First matching rule wins in order
- Powers `Rule-Based (5)` dashboard toggle
- Source: [`src/hackathon/report/dashboard.py`](../src/hackathon/report/dashboard.py)

### Step 7 / 7 — Render 2D Map & UI

![2D Cluster Map & Diagnostics](./screenshots/dashboard-technical.png)

- PCA squashes signals into 2D map
- Silhouette score audits cluster separation
- Highlights top 3 drivers per customer
- Toggles AI view against Hard Rules
- Source: [`src/hackathon/report/dashboard.py`](../src/hackathon/report/dashboard.py)

---

## 4. At-a-Glance Method Comparison

| Output | Classes | Method | Auto-Adapts? |
| :--- | :--- | :--- | :--- |
| **Spend Persona** | 5 personas | **Unsupervised GMM Clustering** | Yes |
| **Primary Segment** | 6 segments | **Weighted Soft Scoring** | Yes |
| **Payment & Trend** | 5 pay / 4 trend | **Weighted Soft Scoring** | Yes |
| **Rule-Based View** | 5 segments | **Fixed `if/else` Waterfall** | No |
