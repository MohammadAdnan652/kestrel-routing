# Evidence: does it work, and how often does it not?

All numbers come from `python train.py --data data/` → `reports/metrics.json`. Re-running gives the same numbers (fixed split, no randomness in training).

## What "right" means

`team_label` is the queue the **vendor bot** picked at intake (Tanmay: *"team_label is the queue the bot put each request in"*). `resolution_log.final_team` is the team that **closed** the request (ops policy s.3). They disagree on **22.8%** of the 10,822 historical requests. That is the bot's misroute rate.

So I score against **final_team**, mapped to the current team names (Installations → Installs & Demo, Consumables → Filters & Consumables, renamed 15 Jan 2026 with no change in duties).

## How I tested

- **Time split, not random.** Trained on Apr 2025 – Mar 2026 (8,687 requests). Tested on **Apr – Jun 2026 (2,135 requests)**, which I never trained on. That mirrors the real job: the hidden test set is Jul – Sep 2026, all on the new CRM, all after the rename.
- **Metric: accuracy** (share of requests sent to the team that closed them). Every misroute costs the same Rs ~698, so plain accuracy maps straight to rupees. Macro-F1 is reported alongside so a small team can't hide.
- 95% confidence interval by bootstrap (2,000 resamples).

## Results on Apr – Jun 2026 (held out)

| Router | Matches the team that closed it | Macro-F1 |
|---|---|---|
| Vendor bot (today) | **76.7%** | 0.78 |
| Model trained to copy the bot's labels (the literal ask) | 76.4% (and **95.6%** vs the bot's own labels) | 0.78 |
| **This model (trained on outcomes)** | **83.8%** (95% CI 82.4–85.4%) | 0.84 |

The "copy the bot" model shows the trap in the brief. Hitting 90%+ "match to the labels" is easy (95.6%), but it reproduces the bot's mistakes and leaves misroutes where they are.

### Per team (recall = share of that team's requests that reach it first time)

| Team | Requests | This model | Bot |
|---|---|---|---|
| Repairs | 498 | 89.8% | 77.3% |
| Installs & Demo | 321 | 84.1% | 69.8% |
| Returns & Replacement | 326 | 82.5% | 73.0% |
| Billing | 255 | 85.5% | 85.9% |
| Filters & Consumables | 207 | 81.2% | 83.6% |
| Warranty Claims | 259 | 80.3% | 73.4% |
| Product Advice | 269 | 78.1% | 77.3% |

Confusion matrix: `reports/confusion_valid.csv`.

### Is it stable? Rolling monthly backtest

For each of the last six months, I trained only on the months before it and scored that month.

| Month | Requests | This model | Bot |
|---|---|---|---|
| Jan 2026 | 703 | 83.8% | 78.2% |
| Feb 2026 | 688 | 82.9% | 75.3% |
| Mar 2026 | 777 | 85.8% | 78.8% |
| Apr 2026 | 697 | 85.2% | 78.9% |
| May 2026 | 734 | 84.1% | 77.0% |
| Jun 2026 | 704 | 82.4% | 74.2% |
| **Mean** | | **84.0%** | **77.1%** |

The model beats the bot by 5.6–8.2 points every month. No month falls below 82%.

## Where it fails, and why

**1. Vague "call me back" requests: 14.4% of volume, 19.5% right.** Messages like *"please call back regarding water purifier"*, *"need help with my mixer"* and *"someone contact me about my fan"* say nothing about the problem. In 18 months of history they end up spread over all seven teams (largest share: Repairs at 21%). Product, warranty and channel don't help: I tested a per-product lookup and it scored 21%. **No router can do better than a guess here.** The bot sends 82% of them to Repairs. The service flags every one of them **"check on pickup"**. The real fix is one clarifying question at intake (see the memo).

**2. Everything else: 94.6% right.** The remaining errors are mostly:
- **Two requests in one message**, e.g. *"want to return the cooktop, need help with my cooktop"*. Either team is defensible, and history splits.
- **Noise in the outcomes themselves.** About 2% of perfectly clear requests (*"need replacement filter for purifier"*) were closed by an unrelated team. That caps any model at about 98% on clear requests.

**3. Confidence is meaningful.** 83.8% of requests come out at ≥60% confidence, and those are **95.8%** right. The other 16.2% are **22.0%** right. The "check on pickup" flag tells agents exactly which requests to look at.

Most common mistakes (Apr – Jun): Returns→Repairs 26, Product Advice→Repairs 25, Installs→Repairs 20, Warranty→Repairs 19. Almost all of these are vague or two-request messages.

## Data problems found and handled

| Problem | Where | What I did |
|---|---|---|
| Two teams renamed 15 Jan 2026 | labels, resolution log | Mapped old → new names. Output always uses current names. |
| Garbled characters (`urgÃ©nt`, `Ã¢â‚¬Â¦`) | 480 legacy Zoho rows | Reversed the Windows-1252/UTF-8 mix-up (some rows double-encoded), then stripped accents. |
| Zoho resolution times in UTC, not IST | `resolved_at` for legacy rows | Added 5h30. **1,140 requests "resolved before they were created" → 0.** Matters only for workload and timing, not routing. |
| "I paid…" sent to Billing | bot | 34% of what the bot sends to Billing is not a payment problem (policy s.3). The model learns this from outcomes. The service says so in its reasons. |
| Order and registration numbers in text | all | Removed. They are identifiers, not signal. |

## What the score on the hidden test should be

**~84% accuracy against the team that closed each request (likely range 82–86%).** The test window is the same length as my validation window, has the same share of vague requests (14.65% vs 14.38%), and is entirely post-rename CRM data. The final model is trained on all 15 months, so it has slightly more data than the validated one. If the hidden key were the bot's intake label instead, expect ~80%. I chose not to optimise for that, for the reason above.

## Reproduce

```
python train.py --data data/      # ~5 s on a laptop
python -m pytest -q               # 5 tests, needs only model.joblib
python scripts/findings.py data/  # the data facts that shaped the design
python scripts/experiments.py     # every model variant tried
```
