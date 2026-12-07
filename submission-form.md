# Submission form: Task 1, Kestrel Home service-request routing

## What did you build, and what business outcome does it move? State the number and the money.

A router that sends each new service request to the team that will actually close it, with plain-English reasons and a "check on pickup" flag when it's unsure. It's a small web service (one JSON endpoint plus one agent screen) that runs on a laptop with no API key.

It moves **first-time-right routing from 77% (vendor bot) to 84%** on the most recent three months held out (2,135 requests). That cuts misroutes ~30%, from ~169 to ~118 a month. At Rs ~698 per misroute (1.44 transfers × Rs 305 + Rs 260 extra contact, from the ops policy), that is **Rs 36,000/month less transfer cost plus the Rs 26,700/month licence: ~Rs 63,000/month, ~Rs 7.6 lakh/year**. Run cost is Rs 0 per request.

## What score do you expect predictions.csv to get on the hidden outcomes, on which metric, and why that metric? Say how you estimated it.

**~84% accuracy (range 82–86%) against the team that finally resolved each request** (resolution_log.final_team, renamed teams mapped to current names).

- **Why accuracy:** every misroute costs the same (~Rs 698), so the share routed right converts directly to rupees and to Meenal's transfer count. I also report macro-F1 (0.84) so small teams can't hide.
- **Why final team, not team_label:** team_label is the bot's intake guess and disagrees with the closing team 22.8% of the time. "Outcomes you do not have" means where requests ended up.
- **How estimated:** time-based holdout. I trained on Apr 2025 – Mar 2026 and scored on Apr – Jun 2026, the same length as the Jul – Sep test window, also all CRM and post-rename. Result: 83.84%, bootstrap 95% CI 82.4–85.4%. The test set has the same share of vague "call me back" requests as validation (14.65% vs 14.38%), and those are what drive the error rate. The final model is trained on all 15 months, so it should be equal or slightly better.
- If the key turns out to be the bot's intake label instead, expect ~80%. I deliberately did not optimise for that.

## How do you know it works? Sample size, how you checked, error rate, and the kind of case it gets wrong.

- **Sample:** 2,135 held-out requests (Apr – Jun 2026), strictly later than all training data. A rolling backtest over Jan – Jun 2026 (4,303 requests, each month predicted by a model trained only on earlier months) scores 82.4–85.8% every month, mean 84.0%, against the bot's 77.1%.
- **Error rate:** 16.2% overall, against 23.3% for the bot on the same requests. Per-team recall ranges from 78% (Product Advice) to 90% (Repairs). It beats the bot on 5 of 7 teams and roughly ties on Billing and Filters.
- **What it gets wrong:**
  1. **Vague requests** ("please call back regarding water purifier", "need help with my mixer"): 14.4% of volume, only 19.5% right. History spreads them across all seven teams (largest share 21%). Product, warranty and channel didn't help when I tested them (a per-product lookup scored 21%). Every one of them is flagged.
  2. **Two requests in one message** ("want to return the cooktop, need help with my cooktop"), where either team is defensible.
  3. **~2% outcome noise**: clear requests closed by an unrelated team.
- On everything except vague requests it's **94.6%** right. Requests at ≥60% confidence (84% of volume) are **95.8%** right. The rest are 22% right, and that is what the "check on pickup" flag is for.
- **Checks:** 5 automated tests (text cleaning, vague detection, predictions file shape matches the sample, endpoint contract including bad input). A fresh virtualenv install from `requirements.txt` with no data present passes them. Full write-up: `reports/evaluation.md`.

## Did you change, narrow, or push back on the client's ask? What, when, and why.

Yes. **I pushed back on the 90%-match-to-labels target** at the start, once I'd joined train.csv to resolution_log.csv. The labels are the bot's own intake queues (Tanmay's email). Matching them means copying the bot: I trained that model, and it hits 95.6% on the labels but only 76.4% on outcomes, i.e. zero improvement for Rs 3.2 lakh saved. I retargeted to the closing team, and say so plainly in the memo.

I also **narrowed the claim**: no router can hit 90% on outcomes today, because ~15% of requests carry no routable information. The memo recommends fixing that at intake (one question) rather than pretending a model can.

Finally, I **took Farhan's constraint as a requirement**: zero per-request AI cost by default. The LLM second opinion is off unless explicitly switched on.

## What is wrong with what you are handing us? Be specific.

- **Rupee maths assumes** the model's misroutes cost the same 1.44 transfers as the bot's. That is untested; the two-week shadow run should measure it.
- **The Rs 55k/month "intake question" saving is an estimate.** It assumes asking costs nothing extra and that clarified requests route ~95% right.
- **The 60% confidence threshold was picked on the same validation window** I report results on, so the 95.8%/22% split is slightly optimistic.
- **The backtest covers only the last six months** (Jan – Jun 2026, all on the new CRM). I did not backtest the 2025 Zoho months.
- **Vague detection is hand-written patterns** built from phrasings seen in the data. New phrasings won't get the flag (they'll still be routed, and most will fall under the low-confidence flag).
- **"Key words" reasons are sometimes unhelpful** (e.g. "water", "bottom"). They're the model's real top features, not curated explanations.
- **The LLM second opinion is untested.** I never measured whether it helps, and the model name may need updating.
- **The service is pilot-grade:** single-process stdlib HTTP server, no auth, no request logging, no rate limit. `model.joblib` is a pickle: only load the one from this repo.
- **Library versions are pinned** (scikit-learn 1.9.1, pandas 3.0.5 → Python 3.11+). Upgrading means retraining.
- **Workload figures count the closing team only.** Time spent by teams that passed a request on isn't captured.
- **Policy tension:** ops-policy s.10 forbids publishing customer data, but the brief asks for a public repo. I kept all CSVs out (git-ignored). predictions.csv (IDs + team only) and model.joblib (phrase weights, IDs stripped, phrases seen ≥2 times) are committed as required. Kestrel should confirm they are comfortable with that.

## What did you deliberately leave out, and why that rather than something else?

- **An LLM as the main classifier.** Clear requests are already ~95% right with a model that costs nothing to run. The hard 15% is unanswerable from the text, so an LLM can't fix it either. It would add a recurring bill Farhan explicitly doesn't want.
- **Deep models / embeddings.** I tried SVM, character n-grams and different regularisation; all landed at 83.5–84.2%. More complexity bought nothing measurable.
- **Squeezing the last 0.4%** (best variant 84.2% vs 83.8%). Within noise, and tuning on the validation set would inflate my estimate.
- **Auth, logging, deployment, a database.** A small thing that runs beats a large thing that doesn't. These matter after the shadow run, not before.

## Anything you built or found that nobody asked for?

- **Headcount view (Ritu asked which teams are busiest).** By what teams actually close, the bot's queue view overstates Repairs (+24%), Billing (+29%) and Filters (+38%) and understates Installs, Returns, Warranty and Advice. Planning headcount on bot labels would staff the wrong teams. This is in the memo.
- **UTC bug quantified:** 1,140 legacy requests appear resolved before they were created. After the +5h30 fix: 0.
- **34% of what the bot sends to Billing isn't a billing problem.** That confirms Meenal's complaint and the policy's "paid ≠ Billing" rule. The service states that reason explicitly when a payment is mentioned.
- **The "copy the bot" model**, kept in `train.py` as evidence of why the literal target is the wrong one.

## What did you use AI for? Which tools and models, where they helped, where they wasted your time, what you threw away. Link your three-minute screen recording here.

Honest answer: **almost all of it.** I handed this task to an AI agent end to end.

- **Tool / model:** Claude (Anthropic), Claude Opus 5.5 in the Claude app, running as an agent with a browser, a Linux workspace and Python. No other assistants.
- **Cost:** Rs 0 beyond my existing Claude subscription. No paid API calls to build or run the product. The shipped router makes none by default.
- **Where it helped:** it read the whole pack (email thread, policy PDF, CSVs) and caught the central problem quickly: team_label is the bot's guess, and it agrees with the closing team only 77% of the time. It also caught the team renames, the garbled Zoho text, the UTC timestamps, "paid ≠ Billing" and the vague "call me" requests. It wrote the cleaning, training, evaluation, backtest, service, tests, memo and this form, and ran every experiment.
- **Where it wasted time:** getting the data into its workspace (its sandbox couldn't reach the file host, so it went via the browser). It also needed three rounds to make the vague-request detection match the real phrasings, and its first explanation strings were noisy single words ("from", "bottom") until it re-ranked them to prefer phrases.
- **Thrown away:** the bot-label target (a copy-the-bot model hits 92–96% on labels but ~77% on outcomes); SVM, character n-grams and regularisation tuning (all 83.5–84.2%, no real gain); a per-product rule for vague requests (21%, same as guessing); an LLM-first design (recurring cost, and nothing to gain on requests that contain no information).
- **Inside the product:** an optional Claude second opinion on flagged requests only. It is off by default and fails politely without a key.

**Screen recording (2 min 51 s, captioned, no voiceover):** https://github.com/MohammadAdnan652/kestrel-routing/blob/main/walkthrough.mp4

## Someone picks this up on Monday and you are unreachable. The three things they need to know.

1. **The target is the team that closed the request (`final_team`), not `team_label`.** Don't "fix" it back. The labels are the bot's guesses, and copying them is the trap.
2. **The data is not in the repo** (ops policy s.10). Put the pack CSVs in `data/` and run `python train.py --data data/`. That regenerates `model.joblib`, `predictions.csv` and every number in `reports/metrics.json` in ~5 seconds. The model is tied to the pinned library versions, so retrain after any upgrade.
3. **~15% of requests are vague and unroutable from text.** They're flagged `needs_check`. The real fix is an intake question, not a better model. The confidence threshold is `LOW_CONFIDENCE` in `kestrel/model.py` and the vague patterns are in `kestrel/preprocess.py`.

## Honest hours spent. One number.

**2**

## GitHub repo link

https://github.com/MohammadAdnan652/kestrel-routing
