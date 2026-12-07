"""Router model: TF-IDF on cleaned text + one-hot metadata -> logistic regression.

Target is the team that actually CLOSED the request (resolution_log.final_team),
not the vendor bot's intake label. See README / memo for why.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder

from .preprocess import PAYMENT_MENTION, clean_text, is_vague

META_COLS = ["product_family", "channel", "warranty_status"]

# Below this confidence a request is sent to its predicted team but flagged
# "check on pickup". Chosen on the validation month split (see reports/).
LOW_CONFIDENCE = 0.60

_STOP = {"for", "of", "the", "my", "to", "is", "on", "from", "with", "and", "a", "in", "product",
         "sir", "hi", "hello", "team", "namaste", "good", "morning", "pls", "please", "thanks",
         "asap", "urgent", "kindly", "resolve", "very", "disappointed", "reg", "no", "order", "i",
         "did", "up", "me", "about", "need", "want", "not"}


@dataclass
class Router:
    vec: TfidfVectorizer
    ohe: OneHotEncoder
    clf: LogisticRegression

    # ---------- training ----------
    @classmethod
    def fit(cls, df: pd.DataFrame, y: pd.Series, C: float = 4.0) -> "Router":
        text = df["request_text"].map(clean_text)
        vec = TfidfVectorizer(ngram_range=(1, 3), min_df=2, sublinear_tf=True)
        ohe = OneHotEncoder(handle_unknown="ignore")
        X = sparse.hstack([vec.fit_transform(text), ohe.fit_transform(df[META_COLS].fillna(""))]).tocsr()
        clf = LogisticRegression(C=C, max_iter=3000)
        clf.fit(X, y)
        return cls(vec, ohe, clf)

    # ---------- inference ----------
    def _X(self, df: pd.DataFrame):
        text = df["request_text"].map(clean_text)
        return sparse.hstack([self.vec.transform(text), self.ohe.transform(df[META_COLS].fillna(""))]).tocsr(), text

    def predict_proba(self, df: pd.DataFrame) -> pd.DataFrame:
        X, _ = self._X(df)
        return pd.DataFrame(self.clf.predict_proba(X), columns=self.clf.classes_, index=df.index)

    def predict(self, df: pd.DataFrame) -> pd.Series:
        P = self.predict_proba(df)
        return P.idxmax(axis=1)

    def explain(self, record: dict, top_k: int = 4) -> dict:
        """Prediction plus reasons a service-desk agent can read."""
        df = pd.DataFrame([{c: record.get(c, "") for c in ["request_text", *META_COLS]}])
        X, text = self._X(df)
        probs = self.clf.predict_proba(X)[0]
        order = np.argsort(probs)[::-1]
        classes = self.clf.classes_
        team = classes[order[0]]
        conf = float(probs[order[0]])

        # word-level evidence: tf-idf value x class weight, text features only
        n_text = len(self.vec.vocabulary_)
        row = X[0, :n_text].tocoo()
        cls_idx = list(classes).index(team)
        vocab = self.vec.get_feature_names_out()
        # rank by contribution, nudging longer phrases up so agents see
        # "leaking water from bottom" rather than "bottom"
        contrib = sorted(
            ((vocab[j], v * self.clf.coef_[cls_idx, j]) for j, v in zip(row.col, row.data)),
            key=lambda t: -(t[1] * (1 + 0.6 * (len(t[0].split()) - 1))),
        )
        phrases = []
        for p, w in contrib:
            if w <= 0 or len(phrases) >= top_k:
                continue
            words = p.split()
            if all(x in _STOP for x in words):
                continue
            if any(set(words) & set(q.split()) for q in phrases):
                continue  # keep the evidence list short: no overlapping n-grams
            phrases.append(p)
        phrases = [p.replace("product", "<product>") for p in phrases]

        reasons = []
        if phrases:
            reasons.append("Key words: " + ", ".join(f'"{p}"' for p in phrases))
        cleaned = text.iloc[0]
        vague = is_vague(cleaned)
        if vague:
            reasons.append(
                "Customer asks to be contacted but does not say what is wrong. In past data these end up "
                "spread across all seven teams, so this is a best guess: confirm the issue on first contact."
            )
        if PAYMENT_MENTION.search(cleaned) and team != "Billing":
            reasons.append(
                "Mentions a payment, but the problem is not the payment itself, so not Billing (ops policy s.3)."
            )
        runner = classes[order[1]]
        if conf < LOW_CONFIDENCE:
            reasons.append(f"Low confidence ({conf:.0%}). Second choice: {runner} ({probs[order[1]]:.0%}).")

        return {
            "team": team,
            "confidence": round(conf, 3),
            "needs_check": bool(conf < LOW_CONFIDENCE or vague),
            "alternatives": [
                {"team": classes[i], "probability": round(float(probs[i]), 3)} for i in order[1:3]
            ],
            "reasons": reasons,
        }

