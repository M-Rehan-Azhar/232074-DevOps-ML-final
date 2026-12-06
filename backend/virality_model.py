"""Serving-side model logic for the virality predictor.

This module is the single source of truth for feature preparation: the
training code in ``ml/`` imports ``prepare_features`` from here, so training
and serving can never drift apart.

The deployed artifact is *pickle-free*: two CatBoost models in CatBoost's
native ``.cbm`` format plus a JSON model card that holds the schema, the
isotonic calibration curves, decision thresholds and evaluation metrics.
Loading it never executes arbitrary Python code.

Two prediction heads are served:

* ``reach``  - original target: top quartile of viral_coefficient across all
  posts. Our audit shows this is almost entirely explained by audience size.
* ``rav``    - Reach-Adjusted Virality: top quartile *among comparable posts*
  (same platform, same follower band, same measurement window). This is the
  part of virality a creator can actually influence.
"""

from __future__ import annotations

import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------- schema
INPUT_FEATURES = [
    "platform", "hour_of_day", "day_of_week",
    "followers", "account_age_days", "verified",
    "topic", "language", "content_length", "media_type", "num_hashtags",
    "sentiment_category", "sentiment_positive", "sentiment_negative", "sentiment_neutral",
    "toxicity_score", "location",
]
# Columns read from the raw dataset (is_weekend is re-derived, never trusted).
RAW_FEATURES = INPUT_FEATURES
DERIVED_FEATURES = ["is_weekend", "follower_growth_rate"]
MODEL_FEATURES = INPUT_FEATURES + DERIVED_FEATURES
CATEGORICAL_FEATURES = ["platform", "day_of_week", "topic", "language",
                        "media_type", "sentiment_category", "location"]
SENTIMENT = ["sentiment_positive", "sentiment_negative", "sentiment_neutral"]

# Features the author controls at posting time (used by the posting planner).
CONTROLLABLE = {
    "hour_of_day": list(range(1, 24)),
    "day_of_week": [str(d) for d in range(7)],
    "media_type": ["Image", "Link", "Poll", "Text", "Video"],
    "num_hashtags": [0, 1, 2, 3, 5, 7, 10],
}

FRIENDLY = {
    "platform": "Platform", "hour_of_day": "Posting hour", "day_of_week": "Day of week",
    "is_weekend": "Weekend", "followers": "Followers", "account_age_days": "Account age",
    "verified": "Verified account", "topic": "Topic", "language": "Language",
    "content_length": "Content length", "media_type": "Media type",
    "num_hashtags": "Hashtags", "sentiment_category": "Sentiment",
    "sentiment_positive": "Positive tone", "sentiment_negative": "Negative tone",
    "sentiment_neutral": "Neutral tone", "toxicity_score": "Toxicity",
    "location": "Region", "follower_growth_rate": "Follower growth rate",
}
DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def prepare_features(raw: pd.DataFrame) -> pd.DataFrame:
    """Raw inputs -> model matrix. Used identically in training and serving.

    * sentiment scores are clipped to [0, 1] and renormalised to sum to 1
      (7.5 % of raw rows contain impossible negative probabilities);
    * is_weekend is derived from day_of_week (it is fully determined by it);
    * follower_growth_rate = followers / (account_age_days + 1);
    * categoricals become strings, numerics floats, columns in model order.
    """
    missing = [f for f in INPUT_FEATURES if f not in raw.columns]
    if missing:
        raise ValueError(f"Missing input features: {missing}")
    out = raw[INPUT_FEATURES].copy()
    out["day_of_week"] = pd.to_numeric(out["day_of_week"]).astype(int)
    out["is_weekend"] = out["day_of_week"].isin([5, 6]).astype(float)
    for col in INPUT_FEATURES:
        if col in CATEGORICAL_FEATURES:
            out[col] = out[col].astype(str)
        else:
            out[col] = pd.to_numeric(out[col], errors="raise").astype(float)
    sent = out[SENTIMENT].clip(lower=0.0, upper=1.0)
    total = sent.sum(axis=1).replace(0, 1.0)
    out[SENTIMENT] = sent.div(total, axis=0)
    out["follower_growth_rate"] = out["followers"] / (out["account_age_days"] + 1)
    return out[MODEL_FEATURES]


class IsotonicCurve:
    """Piecewise-linear isotonic calibration stored as plain JSON arrays."""

    def __init__(self, x, y):
        self.x = np.asarray(x, dtype=float)
        self.y = np.asarray(y, dtype=float)

    def __call__(self, p):
        return np.interp(np.asarray(p, dtype=float), self.x, self.y)


class ViralityService:
    def __init__(self, model_dir: Path | str):
        from catboost import CatBoostClassifier  # imported lazily for fast tests

        model_dir = Path(model_dir)
        self.card = json.loads((model_dir / "model_card.json").read_text(encoding="utf-8"))
        self.schema = self.card["schema"]
        self.heads = {}
        for name, head in self.card["heads"].items():
            model = CatBoostClassifier()
            model.load_model(str(model_dir / head["file"]))
            self.heads[name] = {
                "model": model,
                "calibrate": IsotonicCurve(head["calibration"]["x"], head["calibration"]["y"]),
                "threshold": float(head["threshold"]),
                "meta": head,
            }
        self.follower_quantiles = np.asarray(self.card["follower_quantiles"], dtype=float)

    # ------------------------------------------------------------ core
    def _score(self, frame: pd.DataFrame, head: str):
        h = self.heads[head]
        raw = h["model"].predict_proba(frame)[:, 1]
        return raw, h["calibrate"](raw)

    def predict(self, record: dict) -> dict:
        frame = prepare_features(pd.DataFrame([record]))
        result = {}
        for name, h in self.heads.items():
            raw, cal = self._score(frame, name)
            p = float(cal[0])
            result[name] = {
                "probability": p,
                "raw_score": float(raw[0]),
                "threshold": h["threshold"],
                "prediction": int(p >= h["threshold"]),
                "label": h["meta"]["labels"][int(p >= h["threshold"])],
                "base_rate": h["meta"]["base_rate"],
                "lift": p / h["meta"]["base_rate"] if h["meta"]["base_rate"] else None,
            }
        followers = float(record["followers"])
        result["audience_percentile"] = float(
            np.searchsorted(self.follower_quantiles, followers, side="right")
            / len(self.follower_quantiles) * 100)
        return result

    def explain(self, record: dict, head: str = "rav", top: int = 6) -> list[dict]:
        """Per-prediction SHAP contributions (log-odds of the raw model)."""
        from catboost import Pool

        frame = prepare_features(pd.DataFrame([record]))
        model = self.heads[head]["model"]
        pool = Pool(frame, cat_features=CATEGORICAL_FEATURES)
        shap = model.get_feature_importance(data=pool, type="ShapValues")[0][:-1]
        rows = []
        for feature, value in zip(MODEL_FEATURES, shap, strict=False):
            shown = frame.iloc[0][feature]
            if feature == "day_of_week":
                shown = DAYS[int(shown)]
            elif isinstance(shown, float):
                shown = round(shown, 2) if abs(shown) >= 1 else round(shown, 3)
            rows.append({"feature": feature, "label": FRIENDLY.get(feature, feature),
                         "value": shown, "contribution": float(value)})
        rows.sort(key=lambda r: abs(r["contribution"]), reverse=True)
        return rows[:top]

    def _best_combos(self, base: dict, levers: list[str], head: str, top: int):
        options = [CONTROLLABLE[name] for name in levers]
        grid = list(product(*options))
        frame = pd.DataFrame([{**base, **dict(zip(levers, combo, strict=False))} for combo in grid])
        _, cal = self._score(prepare_features(frame), head)
        plans, seen = [], set()
        for i in np.argsort(-cal, kind="stable"):
            settings = {**{k: base[k] for k in CONTROLLABLE}, **dict(zip(levers, grid[i], strict=False))}
            settings["day_of_week"] = str(settings["day_of_week"])
            key = tuple(settings.values())
            if key in seen:
                continue
            seen.add(key)
            settings["day_name"] = DAYS[int(settings["day_of_week"])]
            plans.append({"settings": settings, "probability": float(cal[i])})
            if len(plans) == top:
                break
        return plans

    def plan(self, record: dict, head: str = "rav", top: int = 3) -> dict:
        """Evidence-gated posting planner.

        Only levers whose effect on the RAV label is statistically supported in
        the training data (chi-square, Bonferroni-corrected; see
        ``ml/common.lever_evidence``) may be changed. Optimising the model over
        unsupported levers mostly exploits noise (the optimizer's curse), so that
        'ungated' optimum is returned separately and flagged, never recommended.
        """
        base = {k: record[k] for k in INPUT_FEATURES}
        base["day_of_week"] = str(base["day_of_week"])
        current = float(self._score(prepare_features(pd.DataFrame([base])), head)[1][0])
        evidence = self.card.get("lever_evidence", {})
        supported = [n for n in CONTROLLABLE if evidence.get(n, {}).get("supported")]

        plans = self._best_combos(base, supported, head, top) if supported else []
        for p in plans:
            p["gain"] = p["probability"] - current
        ungated = self._best_combos(base, list(CONTROLLABLE), head, 1)[0]
        ungated["gain"] = ungated["probability"] - current

        levers = {}
        for name, options in CONTROLLABLE.items():
            f = pd.DataFrame([{**base, name: o} for o in options])
            _, p = self._score(prepare_features(f), head)
            ev = evidence.get(name, {})
            levers[name] = {
                "supported": bool(ev.get("supported", False)),
                "p_value": ev.get("p_value"),
                "model": [{"option": DAYS[int(o)] if name == "day_of_week" else o,
                           "probability": float(v)} for o, v in zip(options, p, strict=False)],
                "observed": ev.get("options", []),
            }
        return {"head": head, "current": current, "supported_levers": supported,
                "plans": plans, "ungated_optimum": ungated, "levers": levers,
                "verdict": ("supported" if supported else "no_supported_lever")}
