"""Train, evaluate and predict.

    python train.py --data data/

Reads the Kestrel pack from --data (not committed: ops-policy s.10 forbids
publishing customer data), writes:
    model.joblib                 trained router used by the service
    predictions.csv              one team per test request (repo root)
    reports/metrics.json         every number quoted in README / memo / form
    reports/evaluation.md        human-readable evidence
    reports/private/errors.csv   misrouted validation rows WITH text (git-ignored)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from kestrel.model import LOW_CONFIDENCE, Router
from kestrel.preprocess import TEAMS, canon_team, clean_text, is_vague

TRANSFER_RS = 305      # ops-policy s.4
EXTRA_CONTACT_RS = 260  # ops-policy s.4
LICENCE_RS_YEAR = 320_000
VALID_FROM = "2026-04-01"  # last 3 months of train = same length as test window
SEED = 7


def load(data: Path):
    tr = pd.read_csv(data / "train.csv")
    te = pd.read_csv(data / "test_unlabelled.csv")
    rl = pd.read_csv(data / "resolution_log.csv")
    tr = tr.merge(rl, on="request_id", how="left", validate="one_to_one")
    tr["final"] = tr["final_team"].map(canon_team)
    tr["bot"] = tr["team_label"].map(canon_team)
    tr["created"] = pd.to_datetime(tr["created_at_ist"])
    # Legacy Zoho resolution events are UTC (ops-policy s.9): shift to IST.
    res = pd.to_datetime(tr["resolved_at"])
    legacy = tr["source"].eq("legacy_zoho")
    tr["resolved_ist"] = res.where(~legacy, res + pd.Timedelta(hours=5, minutes=30))
    tr["hours_to_resolve"] = (tr["resolved_ist"] - tr["created"]).dt.total_seconds() / 3600
    tr["hours_raw"] = (res - tr["created"]).dt.total_seconds() / 3600
    return tr, te


def score(y, p):
    return {
        "accuracy": round(accuracy_score(y, p), 4),
        "macro_f1": round(f1_score(y, p, average="macro", labels=TEAMS, zero_division=0), 4),
        "n": int(len(y)),
    }


def bootstrap_ci(y, p, n=2000, seed=SEED):
    rng = np.random.default_rng(seed)
    hit = (np.asarray(y) == np.asarray(p)).astype(float)
    accs = [hit[rng.integers(0, len(hit), len(hit))].mean() for _ in range(n)]
    return [round(float(np.percentile(accs, 2.5)), 4), round(float(np.percentile(accs, 97.5)), 4)]


def rupees_per_month(err_rate, transfers_per_misroute, monthly_volume):
    misroutes = err_rate * monthly_volume
    return misroutes * (transfers_per_misroute * TRANSFER_RS + EXTRA_CONTACT_RS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default=".")
    args = ap.parse_args()
    data, out = Path(args.data), Path(args.out)
    (out / "reports" / "private").mkdir(parents=True, exist_ok=True)

    tr, te = load(data)
    M = {}

    # ---------- data facts ----------
    M["rows"] = {"train": len(tr), "test": len(te)}
    M["bot_vs_final_all"] = score(tr["final"], tr["bot"])
    M["transfers_dist"] = tr["transfers"].value_counts().sort_index().to_dict()
    mis = tr["bot"] != tr["final"]
    M["transfers_per_misroute"] = round(float(tr.loc[mis, "transfers"].mean()), 3)
    M["transfers_when_bot_right"] = round(float(tr.loc[~mis, "transfers"].mean()), 3)
    months = tr["created"].dt.to_period("M").nunique()
    M["monthly_volume_train"] = round(len(tr) / months, 1)
    M["monthly_volume_test"] = round(len(te) / 3, 1)

    # ---------- time split: fit on everything before VALID_FROM ----------
    fit_mask = tr["created"] < VALID_FROM
    va = tr[~fit_mask].copy()
    router = Router.fit(tr[fit_mask], tr.loc[fit_mask, "final"])
    P = router.predict_proba(va)
    va["pred"] = P.idxmax(axis=1)
    va["conf"] = P.max(axis=1)
    va["vague"] = va["request_text"].map(lambda t: is_vague(clean_text(t)))

    M["valid_window"] = {"from": VALID_FROM, "to": str(tr["created"].max().date()), "n": len(va)}
    M["valid_model_vs_final"] = score(va["final"], va["pred"])
    M["valid_model_ci95"] = bootstrap_ci(va["final"], va["pred"])
    M["valid_bot_vs_final"] = score(va["final"], va["bot"])
    # What the client literally asked for: a copy of the bot labels.
    mimic = Router.fit(tr[fit_mask], tr.loc[fit_mask, "bot"])
    va["mimic"] = mimic.predict(va)
    M["valid_mimic_vs_botlabel"] = score(va["bot"], va["mimic"])
    M["valid_mimic_vs_final"] = score(va["final"], va["mimic"])
    M["valid_model_vs_botlabel"] = score(va["bot"], va["pred"])

    va["month"] = va["created"].dt.to_period("M").astype(str)
    M["valid_by_month"] = {
        mth: {"n": int(len(g)), "model": round(float((g.pred == g.final).mean()), 4),
              "bot": round(float((g.bot == g.final).mean()), 4)}
        for mth, g in va.groupby("month")
    }
    # Rolling backtest: for each of the last 6 months, train on everything before it.
    tr["month"] = tr["created"].dt.to_period("M").astype(str)
    bt = {}
    for mth in sorted(tr["month"].unique())[-6:]:
        past, cur = tr[tr["month"] < mth], tr[tr["month"] == mth]
        r_ = Router.fit(past, past["final"])
        bt[mth] = {"n": int(len(cur)), "model": round(float((r_.predict(cur) == cur.final).mean()), 4),
                   "bot": round(float((cur.bot == cur.final).mean()), 4)}
    M["backtest_monthly"] = bt
    M["backtest_mean_model"] = round(float(np.mean([v["model"] for v in bt.values()])), 5)
    M["backtest_mean_bot"] = round(float(np.mean([v["bot"] for v in bt.values()])), 5)

    hi = va["conf"] >= LOW_CONFIDENCE
    M["confidence_split"] = {
        "threshold": LOW_CONFIDENCE,
        "share_high": round(float(hi.mean()), 4),
        "acc_high": round(float((va.loc[hi, "pred"] == va.loc[hi, "final"]).mean()), 4),
        "acc_low": round(float((va.loc[~hi, "pred"] == va.loc[~hi, "final"]).mean()), 4) if (~hi).any() else None,
    }
    M["vague"] = {
        "share": round(float(va["vague"].mean()), 4),
        "acc_on_vague": round(float((va.loc[va.vague, "pred"] == va.loc[va.vague, "final"]).mean()), 4) if va.vague.any() else None,
        "acc_on_rest": round(float((va.loc[~va.vague, "pred"] == va.loc[~va.vague, "final"]).mean()), 4),
    }
    per = {}
    for t in TEAMS:
        m = va["final"] == t
        per[t] = {
            "n": int(m.sum()),
            "model_recall": round(float((va.loc[m, "pred"] == t).mean()), 3) if m.any() else None,
            "bot_recall": round(float((va.loc[m, "bot"] == t).mean()), 3) if m.any() else None,
        }
    M["per_team_valid"] = per
    cm = confusion_matrix(va["final"], va["pred"], labels=TEAMS)
    pd.DataFrame(cm, index=[f"true:{t}" for t in TEAMS], columns=[f"pred:{t}" for t in TEAMS]).to_csv(
        out / "reports" / "confusion_valid.csv"
    )
    top_conf = (
        va[va.pred != va.final].groupby(["final", "pred"]).size().sort_values(ascending=False).head(8)
    )
    M["top_confusions_valid"] = [{"true": a, "pred": b, "n": int(n)} for (a, b), n in top_conf.items()]
    va.loc[va.pred != va.final, ["request_id", "created_at_ist", "product_family", "warranty_status",
                                  "request_text", "bot", "final", "pred", "conf", "vague"]].to_csv(
        out / "reports" / "private" / "errors_valid.csv", index=False)

    # ---------- rupees ----------
    vol = M["monthly_volume_test"]
    tpm = M["transfers_per_misroute"]
    bot_err = 1 - M["valid_bot_vs_final"]["accuracy"]
    mod_err = 1 - M["valid_model_vs_final"]["accuracy"]
    M["rupees"] = {
        "cost_per_misroute": round(tpm * TRANSFER_RS + EXTRA_CONTACT_RS),
        "bot_misroute_cost_month": round(rupees_per_month(bot_err, tpm, vol)),
        "model_misroute_cost_month": round(rupees_per_month(mod_err, tpm, vol)),
        "licence_month": round(LICENCE_RS_YEAR / 12),
    }
    r = M["rupees"]
    r["saving_month"] = r["bot_misroute_cost_month"] - r["model_misroute_cost_month"] + r["licence_month"]
    r["saving_year"] = r["saving_month"] * 12
    r["run_cost_month"] = 0  # runs on CPU, no per-request API calls

    # ---------- workload (headcount question) ----------
    recent = tr[tr["created"] >= VALID_FROM]
    M["workload_recent_3m"] = {
        t: {
            "requests_per_month": round(float((recent["final"] == t).sum() / 3), 1),
            "median_hours_to_resolve": round(float(recent.loc[recent.final == t, "hours_to_resolve"].median()), 1),
        }
        for t in TEAMS
    }
    M["negative_durations"] = {
        "raw": int((tr["hours_raw"] < 0).sum()),
        "after_utc_fix": int((tr["hours_to_resolve"] < 0).sum()),
    }

    # ---------- final model on all data -> predictions ----------
    full = Router.fit(tr, tr["final"])
    joblib.dump(full, out / "model.joblib")
    te_pred = full.predict(te)
    te_conf = full.predict_proba(te).max(axis=1)
    pd.DataFrame({"request_id": te["request_id"], "team": te_pred}).to_csv(out / "predictions.csv", index=False)
    M["test_pred_dist"] = te_pred.value_counts().to_dict()
    M["test_share_low_conf"] = round(float((te_conf < LOW_CONFIDENCE).mean()), 4)

    (out / "reports" / "metrics.json").write_text(json.dumps(M, indent=2))
    print(json.dumps(M, indent=2))


if __name__ == "__main__":
    main()
