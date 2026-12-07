"""The data findings that shaped the design. Usage: python scripts/findings.py data/"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kestrel.preprocess import canon_team, clean_text, is_vague  # noqa: E402

data = Path(sys.argv[1] if len(sys.argv) > 1 else "data")
tr = pd.read_csv(data / "train.csv").merge(pd.read_csv(data / "resolution_log.csv"), on="request_id")
tr["bot"], tr["final"] = tr.team_label.map(canon_team), tr.final_team.map(canon_team)
tr["vague"] = tr.request_text.map(lambda t: is_vague(clean_text(t)))

print(f"1. Bot label == team that closed the request: {(tr.bot == tr.final).mean():.1%} of {len(tr):,}")
b = tr[tr.bot == "Billing"]
print(f"2. Sent to Billing but closed elsewhere:       {(b.final != 'Billing').mean():.1%}  (policy: 'paid' != Billing)")
f = tr[tr.bot == "Filters & Consumables"]
print(f"3. Sent to Filters but closed by Repairs:      {(f.final == 'Repairs').mean():.1%}  (purifier breakdowns)")
v = tr[tr.vague]
print(f"4. Vague 'call me back' requests:              {tr.vague.mean():.1%} of volume")
print(f"   ...largest single team among them:          {v.final.value_counts(normalize=True).iloc[0]:.1%}  (no field predicts them)")
print(f"   ...bot sends them to Repairs:               {(v.bot == 'Repairs').mean():.1%}")
moj = tr.request_text.str.contains("Ã").sum()
print(f"5. Legacy Zoho rows with garbled text:         {moj}")
cr = pd.to_datetime(tr.created_at_ist); rs = pd.to_datetime(tr.resolved_at)
neg = (rs < cr)
print(f"6. 'Resolved before created' (UTC bug):        {neg.sum():,}, all legacy_zoho: {tr.loc[neg, 'source'].eq('legacy_zoho').all()}")
