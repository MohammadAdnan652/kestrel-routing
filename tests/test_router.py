"""Smoke tests that run WITHOUT the data pack (they only need model.joblib).

    python -m pytest -q      (or: python tests/test_router.py)
"""
import json
import os
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from kestrel.preprocess import TEAMS, clean_text, fix_mojibake, is_vague  # noqa: E402


def test_mojibake_is_repaired():
    assert fix_mojibake("urgÃ©nt: installer did not turn up") == "urgént: installer did not turn up"
    assert "Ã" not in clean_text("motor of product burnt smÃ©ll Ã¢â‚¬Â¦")


def test_ids_and_products_are_masked():
    assert clean_text("cancel and return water purifier order KO2607918") == "cancel and return product order"


def test_vague_detection():
    assert is_vague(clean_text("please call back regarding water purifier very disappointed"))
    assert is_vague(clean_text("someone contact me about my fan"))
    assert not is_vague(clean_text("water purifier leaking water from bottom pls call back"))


def test_predictions_file_is_complete():
    pred = pd.read_csv(ROOT / "predictions.csv")
    assert list(pred.columns) == ["request_id", "team"]
    assert pred["request_id"].is_unique
    assert set(pred["team"]) <= set(TEAMS)
    sample = ROOT / "data" / "sample_submission.csv"
    if sample.exists():
        assert pred["request_id"].tolist() == pd.read_csv(sample)["request_id"].tolist()


def _serve():
    os.environ.pop("ROUTER_LLM", None)
    import app

    srv = app.ThreadingHTTPServer(("127.0.0.1", 0), app.Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


def _post(url, body):
    req = urllib.request.Request(url, data=body.encode(), headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_endpoint_contract():
    srv, base = _serve()
    try:
        code, out = _post(base + "/route", json.dumps({
            "request_text": "induction cooktop tripping the mcb, already paid in full",
            "product_family": "Induction Cooktop", "warranty_status": "in_warranty", "channel": "ivr"}))
        assert code == 200 and out["team"] == "Repairs"
        assert out["reasons"] and 0 <= out["confidence"] <= 1
        assert any("not the payment itself" in r for r in out["reasons"])

        code, out = _post(base + "/route", json.dumps({"request_text": "charged twice for my air fryer"}))
        assert code == 200 and out["team"] == "Billing"

        code, out = _post(base + "/route", json.dumps({"request_text": "please call me about my purifier",
                                                       "product_family": "Water Purifier"}))
        assert code == 200 and out["needs_check"] is True

        assert _post(base + "/route", "{}")[0] == 422
        assert _post(base + "/route", "not json")[0] == 400
    finally:
        srv.shutdown()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
