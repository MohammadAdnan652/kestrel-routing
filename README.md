# Kestrel Home: service-request router

Routes a new service request to one of Kestrel's seven teams and explains why, in words a desk agent can read. It runs on a laptop with no API key and no per-request cost.

- **83.8%** of requests go to the team that ends up closing them. The vendor bot manages 76.7% (held-out Apr – Jun 2026, 2,135 requests).
- Saves an estimated **Rs 63,000 a month (~Rs 7.6 lakh a year)**, including the Rs 3.2 lakh licence.
- Flags the ~16% of requests it is unsure about ("check on pickup"). It is 96% right on the rest.
- Holds up over time: a 6-month rolling backtest averages 84.0% against the bot's 77.1%, with no month below 82%.

Memo for Ritu: [`MEMO.md`](MEMO.md) · Evidence: [`reports/evaluation.md`](reports/evaluation.md) · Submission answers: [`submission-form.md`](submission-form.md) · Walkthrough video: [`walkthrough.mp4`](walkthrough.mp4)

## Run it (clean machine, Python 3.11+)

```bash
git clone <this repo> && cd kestrel-routing
python -m venv .venv
# Windows: .venv\Scripts\activate     macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

Open **http://localhost:8000**, paste a customer message, and press *Route request*.

The trained model (`model.joblib`) is committed, so the service starts without the data pack.

### The endpoint

```bash
curl -X POST http://localhost:8000/route -H "Content-Type: application/json" -d '{
  "request_text": "water purifier leaking water from bottom, already paid in full",
  "product_family": "Water Purifier", "warranty_status": "in_warranty", "channel": "whatsapp"}'
```

```json
{"team": "Repairs", "confidence": 0.907, "needs_check": false,
 "alternatives": [{"team": "Warranty Claims", "probability": 0.036}, ...],
 "reasons": ["Key words: \"bottom\", \"leaking\", \"water\", \"paid\"",
             "Mentions a payment, but the problem is not the payment itself, so not Billing (ops policy s.3)."]}
```

Only `request_text` is required. `product_family`, `warranty_status` and `channel` improve the answer a little. Bad input returns `400`/`422` with a message. `GET /health` returns `{"status":"ok"}`.

### Optional AI second opinion (off by default)

Finance asked for no per-request AI bill. The local model needs none. If you want a large language model to give a second opinion on **flagged requests only**:

```bash
ROUTER_LLM=1 ANTHROPIC_API_KEY=sk-... python app.py
```

Without a key, or if the call fails, the service keeps routing and says *"No ANTHROPIC_API_KEY set; using the local model only."* I did not measure whether this helps. On vague requests nobody (human or model) can know the team from the text, so I'd expect little gain. It's there as a switch, not a recommendation.

## Retrain / reproduce every number

The data pack is **not** in this repo: Kestrel's ops policy s.10 says customer data must not go to public repositories. Put the pack's CSVs in `data/`, then:

```bash
python train.py --data data/     # ~5 s. Writes model.joblib, predictions.csv, reports/metrics.json
python -m pytest -q              # 5 tests
```

## How it works

1. **Target = the team that closed the request** (`resolution_log.final_team`), not the bot's intake label (`team_label`). The labels are the bot's guesses, and 22.8% of them were wrong.
2. **Cleaning:** fix garbled legacy Zoho text, map renamed teams to current names, strip order/registration numbers, and replace product names with a `product` token (the team depends on what the customer wants, not which appliance).
3. **Model:** TF-IDF on 1–3-word phrases + product/channel/warranty → logistic regression (scikit-learn). Trains in seconds. Every prediction can be traced to the phrases that drove it.
4. **Reasons:** top phrases, a note when a payment is mentioned but isn't the problem, a flag when the customer never says what is wrong, and a confidence with the runner-up team.

## Files

| Path | What |
|---|---|
| `app.py` | HTTP service: `POST /route`, `GET /health`, `GET /` (screen). Standard library only. |
| `static/index.html` | The agent screen. |
| `kestrel/preprocess.py` | Cleaning, renames, vague-request detection. |
| `kestrel/model.py` | Model and explanations. |
| `train.py` | Training, held-out evaluation, rupee maths, predictions. |
| `model.joblib` | Trained model (phrase weights only; no customer records). |
| `predictions.csv` | One team per `test_unlabelled.csv` request. |
| `reports/` | `evaluation.md`, `metrics.json`, `confusion_valid.csv`. |
| `tests/` | Smoke tests for cleaning, the predictions file and the endpoint. |
| `scripts/findings.py` | The data facts that shaped the design (needs `data/`). |
| `scripts/experiments.py` | Every model variant tried, plus the copy-the-bot model (needs `data/`). |
| `walkthrough.mp4` | 3-minute captioned walkthrough: tried / changed / threw away. |
