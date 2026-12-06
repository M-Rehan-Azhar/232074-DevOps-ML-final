"""Train, calibrate and package the production model (two heads).

Run from the project root (needs the full dataset in data/):
    python ml/train.py

Protocol (fixes the issues found in the original notebook):
  * user-disjoint 70/15/15 split - no account appears in two splits;
  * target thresholds are fitted on the training split only;
  * early stopping uses a 10 % inner slice of the training split, so the
    validation split is untouched until calibration / threshold selection;
  * isotonic calibration on the validation split (balanced class weights
    inflate raw scores);
  * the F1 decision threshold is chosen on *calibrated* validation scores;
  * the test split is scored exactly once.

Outputs (pickle-free):
  backend/models/reach_model.cbm, backend/models/rav_model.cbm
  backend/models/model_card.json
  backend/tests/fixtures/eval_sample.csv   (frozen slice for the CI quality gate)
  backend/test_payload.json, data/sample_inputs.csv
  frontend/src/app/feature-schema.ts
"""

from __future__ import annotations

import hashlib
import json
import platform as _platform
from datetime import UTC, datetime

import catboost
import numpy as np
import pandas as pd
import sklearn
from catboost import CatBoostClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from common import (
    CATEGORICAL_FEATURES,
    DATASET,
    MODEL_FEATURES,
    RANDOM_STATE,
    RAW_FEATURES,
    ROOT,
    TARGET_QUANTILE,
    RavStrata,
    best_f1_threshold,
    classification_metrics,
    data_quality_report,
    features,
    global_target,
    lever_evidence,
    load_dataset,
    split_grouped,
)

MODELS = ROOT / "backend" / "models"
BASE_PARAMS = dict(iterations=1000, loss_function="Logloss", eval_metric="AUC",
                   auto_class_weights="Balanced", random_seed=RANDOM_STATE,
                   allow_writing_files=False, verbose=False, thread_count=-1)
# Small grid, selected on validation ROC-AUC (never on test). The original
# notebook configuration is the first entry.
CONFIGS = [
    {"depth": 7, "learning_rate": 0.06, "l2_leaf_reg": 5},
    {"depth": 5, "learning_rate": 0.05, "l2_leaf_reg": 10},
    {"depth": 4, "learning_rate": 0.04, "l2_leaf_reg": 20, "rsm": 0.5},
]
LABELS = {
    "reach": ["Unlikely top-quartile reach", "Likely top-quartile reach"],
    "rav": ["Below-typical breakout chance", "Above-typical breakout chance"],
}
DESCRIPTIONS = {
    "reach": ("Probability that the post lands in the top 25 % of viral_coefficient across "
              "all posts. Dominated by audience size."),
    "rav": ("Reach-Adjusted Virality: probability that the post beats 75 % of comparable "
            "posts (same platform, same follower band, same measurement window)."),
}


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def train_head(name, X, y, tr, va, te):
    rng = np.random.default_rng(RANDOM_STATE)
    es = rng.random(len(tr)) < 0.10
    fit_idx, es_idx = tr[~es], tr[es]
    from sklearn.metrics import roc_auc_score
    selection, best = [], None
    for cfg in CONFIGS:
        m = CatBoostClassifier(**BASE_PARAMS, **cfg)
        m.fit(X.iloc[fit_idx], y.iloc[fit_idx], cat_features=CATEGORICAL_FEATURES,
              eval_set=(X.iloc[es_idx], y.iloc[es_idx]), early_stopping_rounds=60)
        auc = float(roc_auc_score(y.iloc[va], m.predict_proba(X.iloc[va])[:, 1]))
        selection.append({**cfg, "trees": int(m.tree_count_), "validation_roc_auc": auc})
        print(f"[{name}] {cfg} trees={m.tree_count_} val_auc={auc:.4f}")
        if best is None or auc > best[0]:
            best = (auc, m, cfg)
    model = best[1]
    pv = model.predict_proba(X.iloc[va])[:, 1]
    pt = model.predict_proba(X.iloc[te])[:, 1]
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(pv, y.iloc[va])
    pv_cal, pt_cal = iso.predict(pv), iso.predict(pt)
    threshold = best_f1_threshold(y.iloc[va], pv_cal)
    yt = y.iloc[te].to_numpy()

    lr = LogisticRegression(max_iter=1000).fit(np.log1p(X.iloc[tr][["followers"]]), y.iloc[tr])
    pf_va = lr.predict_proba(np.log1p(X.iloc[va][["followers"]]))[:, 1]
    pf_te = lr.predict_proba(np.log1p(X.iloc[te][["followers"]]))[:, 1]

    model.save_model(str(MODELS / f"{name}_model.cbm"))
    importance = sorted(zip(MODEL_FEATURES, model.get_feature_importance(), strict=False), key=lambda t: -t[1])
    head = {
        "file": f"{name}_model.cbm",
        "description": DESCRIPTIONS[name],
        "labels": LABELS[name],
        "threshold": threshold,
        "base_rate": float(y.iloc[tr].mean()),
        "trees": int(model.tree_count_),
        "hyperparameters": best[2],
        "model_selection": selection,
        "test_metrics": classification_metrics(yt, pt_cal, threshold),
        "test_metrics_uncalibrated": classification_metrics(yt, pt, best_f1_threshold(y.iloc[va], pv)),
        "followers_only_baseline": classification_metrics(yt, pf_te, best_f1_threshold(y.iloc[va], pf_va)),
        "feature_importance": [{"feature": f, "importance": round(float(v), 3)} for f, v in importance],
        "calibration": {"x": iso.X_thresholds_.tolist(), "y": iso.y_thresholds_.tolist()},
    }
    print(f"[{name}] trees={head['trees']} thr={threshold:.3f}",
          {k: round(v, 4) for k, v in head["test_metrics"].items() if isinstance(v, float)})
    return head, pt_cal


def build_schema(df_train: pd.DataFrame) -> dict:
    schema = {}
    for col in RAW_FEATURES:
        if col in CATEGORICAL_FEATURES:
            schema[col] = {"kind": "category",
                           "options": sorted(df_train[col].astype(str).unique().tolist(),
                                             key=lambda s: (len(s), s) if col == "day_of_week" else s)}
        else:
            lo, hi = float(df_train[col].min()), float(df_train[col].max())
            schema[col] = {"kind": "number", "min": lo, "max": hi}
    # Sentiment scores are probabilities; out-of-range raw values are data errors.
    for col in ("sentiment_positive", "sentiment_negative", "sentiment_neutral"):
        schema[col].update(min=0.0, max=1.0)
    for col in ("verified",):
        schema[col].update(min=0.0, max=1.0)
    return schema


def main():
    MODELS.mkdir(parents=True, exist_ok=True)
    for old in MODELS.glob("*"):
        old.unlink()
    df = load_dataset()
    X = features(df)
    tr, va, te = split_grouped(df)
    print("split sizes", len(tr), len(va), len(te))

    vc_threshold = float(df["viral_coefficient"].iloc[tr].quantile(TARGET_QUANTILE))
    y_reach = global_target(df["viral_coefficient"], vc_threshold)
    strata = RavStrata().fit(df.iloc[tr])
    y_rav = strata.target(df)

    heads, test_probs = {}, {}
    heads["reach"], test_probs["reach"] = train_head("reach", X, y_reach, tr, va, te)
    heads["rav"], test_probs["rav"] = train_head("rav", X, y_rav, tr, va, te)

    card = {
        "model_name": "Reach-Adjusted Virality (RAV) predictor",
        "model_version": "2.0.0",
        "trained_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "student": {"name": "Muhammad Rehan Azhar", "roll_no": "232074"},
        "dataset": {"file": DATASET.name, "sha256": sha256(DATASET), "rows": int(len(df)),
                    "quality": data_quality_report(df)},
        "protocol": {"split": "user-disjoint 70/15/15 (GroupShuffleSplit on user_id)",
                     "sizes": {"train": len(tr), "validation": len(va), "test": len(te)},
                     "early_stopping": "10% inner slice of train",
                     "calibration": "isotonic on validation",
                     "threshold": "max F1 on calibrated validation scores",
                     "random_state": RANDOM_STATE},
        "targets": {"reach": {"viral_coefficient_threshold": vc_threshold,
                              "quantile": TARGET_QUANTILE},
                    "rav": {"strata": int(len(strata.thresholds)),
                            "definition": "platform x follower decile x exposure window"}},
        "features": {"inputs": RAW_FEATURES, "derived": ["is_weekend", "follower_growth_rate"],
                     "categorical": CATEGORICAL_FEATURES},
        "heads": heads,
        "lever_evidence": lever_evidence(df.iloc[tr], y_rav.iloc[tr]),
        "schema": build_schema(df.iloc[tr]),
        "follower_quantiles": np.quantile(df["followers"].iloc[tr], np.linspace(0, 1, 101)).tolist(),
        "versions": {"python": _platform.python_version(), "catboost": catboost.__version__,
                     "scikit_learn": sklearn.__version__, "pandas": pd.__version__},
    }
    audit = ROOT / "research" / "results" / "planner_audit.json"
    if audit.exists():  # produced by ml/planner_audit.py (run after training)
        a = json.loads(audit.read_text(encoding="utf-8"))
        card["planner_audit"] = {k: a[k] for k in ["ungated_promised_gain_mean", "predicted_gap",
                                                   "realised_gap", "realised_gap_ci", "n_posts"]}
    (MODELS / "model_card.json").write_text(json.dumps(card, indent=2), encoding="utf-8")

    # ---- frozen evaluation slice for the CI quality gate (no IDs, no outcomes)
    rng = np.random.default_rng(RANDOM_STATE)
    pick = np.sort(rng.choice(te, size=3000, replace=False))
    sample = df.iloc[pick][RAW_FEATURES].copy()
    sample["y_reach"] = y_reach.iloc[pick].to_numpy()
    sample["y_rav"] = y_rav.iloc[pick].to_numpy()
    fixtures = ROOT / "backend" / "tests" / "fixtures"
    fixtures.mkdir(parents=True, exist_ok=True)
    sample.to_csv(fixtures / "eval_sample.csv", index=False)

    # ---- sample record used by tests, docs and the UI: the first test-split
    # Instagram post from a mid-sized account (10k-100k followers)
    mid = [i for i in te if df["platform"].iat[i] == "Instagram" and 10_000 <= df["followers"].iat[i] <= 100_000]
    first = df.iloc[[mid[0]]][RAW_FEATURES]
    first.to_csv(ROOT / "data" / "sample_inputs.csv", index=False)
    payload = {k: (v.item() if hasattr(v, "item") else v) for k, v in first.iloc[0].items()}
    (ROOT / "backend" / "test_payload.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    export_frontend_schema(card["schema"], payload)
    print("saved model card, eval sample, payload and frontend schema")


def export_frontend_schema(schema: dict, payload: dict) -> None:
    labels = {"hour_of_day": "Posting hour", "day_of_week": "Day of week",
              "account_age_days": "Account age (days)", "verified": "Verified account",
              "content_length": "Content length (characters)", "num_hashtags": "Hashtags",
              "media_type": "Media type", "sentiment_category": "Overall sentiment",
              "sentiment_positive": "Positive", "sentiment_negative": "Negative",
              "sentiment_neutral": "Neutral", "toxicity_score": "Toxicity (0-100)",
              "location": "Audience region", "followers": "Followers"}
    groups = {"platform": "account", "followers": "account", "account_age_days": "account",
              "verified": "account", "hour_of_day": "timing", "day_of_week": "timing",
              "topic": "content", "language": "content", "content_length": "content",
              "media_type": "content", "num_hashtags": "content", "location": "content",
              "sentiment_category": "tone", "sentiment_positive": "tone",
              "sentiment_negative": "tone", "sentiment_neutral": "tone", "toxicity_score": "tone"}
    fields = []
    for name in RAW_FEATURES:
        rule = schema[name]
        entry = {"name": name, "label": labels.get(name, name.replace("_", " ").capitalize()),
                 "kind": rule["kind"], "group": groups[name]}
        if rule["kind"] == "category":
            entry["options"] = rule["options"]
        else:
            entry["min"], entry["max"] = rule["min"], rule["max"]
        fields.append(entry)
    sample = {k: (str(v) if schema[k]["kind"] == "category" else v) for k, v in payload.items()}
    text = "\n".join([
        "// Generated by ml/train.py from backend/models/model_card.json - do not edit by hand.",
        "// The Flask API validates against exactly the same schema.",
        "export type FieldGroup = 'account' | 'timing' | 'content' | 'tone';",
        "export interface Feature {",
        "  name: string;",
        "  label: string;",
        "  kind: 'number' | 'category';",
        "  group: FieldGroup;",
        "  options?: string[];",
        "  min?: number;",
        "  max?: number;",
        "}",
        "",
        f"export const FEATURES: Feature[] = {json.dumps(fields, indent=2)};",
        "",
        f"export const SAMPLE_RECORD: Record<string, string | number> = {json.dumps(sample, indent=2)};",
        "",
    ])
    (ROOT / "frontend" / "src" / "app" / "feature-schema.ts").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
