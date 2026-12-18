# Customer profiles and fraud detection

**Keep the hybrid profiles and existing fraud rules.** Test whether a second check adds enough value to justify the review time.

[Profiles](#spending-profiles) · [Scenarios](#scenario-check) · [Fraud](#fraud-detection) · [Pulse Bank](#pulse-bank) · [Download all four pages](ML_Reports.pdf)

## Spending profiles

![The hybrid grouped all accounts and had the closest match to known spending profiles, with ARI 0.984.](profiles.png)

## Scenario check

![The hybrid led under financial stress. K-Means led when behaviour changed suddenly.](scenarios.png)

## Fraud detection

![Out of 512 simulated fraud events, rules found 268 and the eight-input ensemble found 84 at equal review volume.](fraud.png)

## Pulse Bank

![On fresh streams, LOF caught 25 events missed by rules but also raised 324 false alerts.](pulse.png)

<details>
<summary>What the numbers mean and how to reproduce them</summary>

- **Scope** — Account spending profiles only. The six business segments were outside this test.
- **Match** — Adjusted Rand Index (ARI) compares group membership with hidden labels. A score of 1 means perfect agreement, 0 means chance-level agreement.
- **Stability** — We regrouped five 80% samples and checked whether the same accounts stayed together.
- **Coverage** — The share assigned to a group. Silhouette and Davies–Bouldin exclude unassigned accounts.
- **Recall** — The share of simulated fraud events detected. Precision measures how many alerts were correct.
- **Review budget** — We ranked transactions after each test and took as many alerts as the rules generated. Nobody reviewed real transactions.
- **New run** — Different random seeds, same simulator. The original Pulse Bank replay scored complete statements separately.

[Profile and fraud results](data/comparison.json) · [Pulse Bank results](data/pulse.json) · [Statement replay](data/replay.json) · [Methods](../../SPEC.md#eval-2-offline-model-comparison)

Run from the project root with Python 3.12 and uv. The original statement replay is archived separately.

```bash
uv run python -m hackathon.eval.comparison
uv run python -m hackathon.eval.pulse
```

</details>
