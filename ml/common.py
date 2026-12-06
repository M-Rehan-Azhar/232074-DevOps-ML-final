"""Shared data preparation for training and research experiments.

Everything that decides *what the model sees* lives here so that the research
experiments, the production training script and the serving code
(backend/virality_model.py) apply exactly the same rules.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

# The serving-side feature logic is the single source of truth.
from virality_model import (  # noqa: E402, F401  (re-exported for ml/ scripts)
    CATEGORICAL_FEATURES,
    MODEL_FEATURES,
    RAW_FEATURES,
    prepare_features,
)

DATASET = ROOT / "data" / "multi_platform_social_sentiment_evolution.csv"
RANDOM_STATE = 42
TARGET_QUANTILE = 0.75

# Columns that only exist *after* a post has been published. They are never
# model inputs; viral_coefficient and hours_since_post are used only to build
# targets / strata.
POST_OUTCOME_COLUMNS = [
    "likes", "shares", "comments", "views", "total_engagement",
    "engagement_rate_per_1k_followers", "viral_coefficient",
    "cross_platform_spread", "hours_since_post",
]

# Feature groups for ablation studies.
GROUPS = {
    "audience": ["followers", "account_age_days", "verified", "follower_growth_rate"],
    "platform": ["platform"],
    "timing": ["hour_of_day", "day_of_week", "is_weekend"],
    "content": ["topic", "language", "content_length", "media_type", "num_hashtags", "location"],
    "sentiment": ["sentiment_category", "sentiment_positive", "sentiment_negative",
                  "sentiment_neutral", "toxicity_score"],
}

EXPOSURE_BINS = [0, 6, 12, 24, 36, 48.0001]          # hours_since_post
EXPOSURE_LABELS = ["0-6h", "6-12h", "12-24h", "24-36h", "36-48h"]


def load_dataset(path: Path = DATASET) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Place multi_platform_social_sentiment_evolution.csv in data/."
        )
    df = pd.read_csv(path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df


def data_quality_report(df: pd.DataFrame) -> dict:
    """Issues found in the raw data that the pipeline has to handle."""
    sent = df[["sentiment_positive", "sentiment_negative", "sentiment_neutral"]]
    weekend_ok = (df["is_weekend"] == df["day_of_week"].isin([5, 6]).astype(int)).all()
    users = df["user_id"].value_counts()
    return {
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "missing_values": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "negative_sentiment_scores": int((sent < 0).any(axis=1).sum()),
        "negative_sentiment_share": float((sent < 0).any(axis=1).mean()),
        "sentiment_sum_max": float(sent.sum(axis=1).max()),
        "hour_of_day_min": int(df["hour_of_day"].min()),
        "is_weekend_fully_determined_by_day": bool(weekend_ok),
        "unique_users": int(users.size),
        "users_with_multiple_posts": int((users > 1).sum()),
        "rows_from_repeat_users": int(df["user_id"].isin(users[users > 1].index).sum()),
        "date_min": str(df["timestamp"].min()),
        "date_max": str(df["timestamp"].max()),
        "zero_viral_coefficient_share": float((df["viral_coefficient"] == 0).mean()),
    }


def features(df: pd.DataFrame) -> pd.DataFrame:
    return prepare_features(df[RAW_FEATURES])


# ---------------------------------------------------------------- targets
def global_target(vc: pd.Series, threshold: float) -> pd.Series:
    """Original definition: top quartile of viral_coefficient across all posts."""
    return (vc > threshold).astype(int)


class RavStrata:
    """Reach-Adjusted Virality (RAV) strata.

    A post is 'RAV-viral' when its viral_coefficient is in the top quartile of
    *comparable* posts: same platform, same audience-size band (follower
    decile) and same exposure window (hours since posting when engagement was
    measured). Quantiles are fitted on training rows only.
    """

    def __init__(self, n_bands: int = 10, quantile: float = TARGET_QUANTILE):
        self.n_bands = n_bands
        self.quantile = quantile

    def fit(self, df: pd.DataFrame) -> RavStrata:
        edges = np.quantile(df["followers"], np.linspace(0, 1, self.n_bands + 1))
        edges[0], edges[-1] = -np.inf, np.inf
        self.follower_edges = np.unique(edges)
        keys = self._keys(df)
        self.thresholds = df.groupby(keys)["viral_coefficient"].quantile(self.quantile)
        self.fallback = float(df["viral_coefficient"].quantile(self.quantile))
        return self

    def _keys(self, df: pd.DataFrame) -> pd.Series:
        band = pd.cut(df["followers"], self.follower_edges, labels=False)
        expo = pd.cut(df["hours_since_post"], EXPOSURE_BINS, labels=False)
        return df["platform"].astype(str) + "|" + band.astype(str) + "|" + expo.astype(str)

    def target(self, df: pd.DataFrame) -> pd.Series:
        thr = self._keys(df).map(self.thresholds).fillna(self.fallback)
        return (df["viral_coefficient"] > thr).astype(int)

    def follower_band(self, followers) -> np.ndarray:
        return pd.cut(pd.Series(followers), self.follower_edges, labels=False).to_numpy()


# ---------------------------------------------------------------- splits
def split_random(df: pd.DataFrame, y: pd.Series, seed: int = RANDOM_STATE):
    """Original notebook protocol: stratified random 70/15/15."""
    from sklearn.model_selection import train_test_split
    idx = np.arange(len(df))
    tr, tmp = train_test_split(idx, test_size=0.30, random_state=seed, stratify=y)
    va, te = train_test_split(tmp, test_size=0.50, random_state=seed, stratify=y.iloc[tmp])
    return tr, va, te


def split_grouped(df: pd.DataFrame, seed: int = RANDOM_STATE):
    """User-disjoint 70/15/15: no account appears in more than one split."""
    from sklearn.model_selection import GroupShuffleSplit
    idx = np.arange(len(df))
    groups = df["user_id"].to_numpy()
    g1 = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=seed)
    tr, tmp = next(g1.split(idx, groups=groups))
    g2 = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=seed)
    va_rel, te_rel = next(g2.split(tmp, groups=groups[tmp]))
    return tr, tmp[va_rel], tmp[te_rel]


def split_temporal(df: pd.DataFrame):
    """Chronological 70/15/15: train on the past, test on the future."""
    order = np.argsort(df["timestamp"].to_numpy(), kind="stable")
    n = len(order)
    a, b = int(n * 0.70), int(n * 0.85)
    return order[:a], order[a:b], order[b:]


# ---------------------------------------------------------------- metrics
def expected_calibration_error(y, p, bins: int = 15) -> float:
    y, p = np.asarray(y), np.asarray(p)
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    ece = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            ece += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(ece)


def classification_metrics(y, p, threshold: float) -> dict:
    from sklearn.metrics import (
        accuracy_score,
        average_precision_score,
        brier_score_loss,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )
    pred = (np.asarray(p) >= threshold).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "brier": float(brier_score_loss(y, p)),
        "ece": expected_calibration_error(y, p),
        "threshold": float(threshold),
        "prevalence": float(np.mean(y)),
        "n": int(len(y)),
    }


def best_f1_threshold(y, p) -> float:
    from sklearn.metrics import precision_recall_curve
    precision, recall, thr = precision_recall_curve(y, p)
    f1 = 2 * precision * recall / (precision + recall + 1e-12)
    return float(thr[int(np.nanargmax(f1[:-1]))])


def paired_bootstrap_auc(y, p_a, p_b, reps: int = 1000, seed: int = RANDOM_STATE) -> dict:
    """95% CI of AUC(a) - AUC(b) on the same test rows."""
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(seed)
    y, p_a, p_b = map(np.asarray, (y, p_a, p_b))
    diffs = []
    n = len(y)
    for _ in range(reps):
        i = rng.integers(0, n, n)
        if y[i].min() == y[i].max():
            continue
        diffs.append(roc_auc_score(y[i], p_a[i]) - roc_auc_score(y[i], p_b[i]))
    diffs = np.array(diffs)
    return {
        "delta": float(roc_auc_score(y, p_a) - roc_auc_score(y, p_b)),
        "ci_low": float(np.percentile(diffs, 2.5)),
        "ci_high": float(np.percentile(diffs, 97.5)),
        "reps": int(len(diffs)),
    }


# ---------------------------------------------------------------- planner evidence
LEVERS = ["hour_of_day", "day_of_week", "media_type", "num_hashtags"]


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return float(centre - half), float(centre + half)


def lever_evidence(df_train: pd.DataFrame, y_train: pd.Series, alpha: float = 0.05) -> dict:
    """Chi-square test per controllable lever on the TRAINING split.

    A lever is 'supported' only if its p-value survives a Bonferroni correction
    over all levers. The planner never recommends changing unsupported levers.
    """
    from scipy.stats import chi2_contingency
    out = {}
    y = np.asarray(y_train)
    for lever in LEVERS:
        values = df_train[lever].astype(str).to_numpy()
        table = pd.crosstab(values, y)
        _, p, _, _ = chi2_contingency(table)
        options = []
        for value in sorted(table.index, key=lambda v: (0, int(v), "") if v.isdigit() else (1, 0, v)):
            n = int(table.loc[value].sum())
            k = int(table.loc[value].get(1, 0))
            lo, hi = wilson(k, n)
            options.append({"option": value, "n": n, "rate": k / n, "ci_low": lo, "ci_high": hi})
        out[lever] = {"p_value": float(p), "supported": bool(p < alpha / len(LEVERS)),
                      "options": options}
    return out
