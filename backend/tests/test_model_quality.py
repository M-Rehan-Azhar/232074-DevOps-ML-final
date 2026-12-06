"""ML quality gate run in CI.

Scores a frozen 3,000-row slice of the user-disjoint test split (no IDs, no
engagement columns) and fails the build if the shipped model is worse than
its own model card says, or if its probabilities stop being calibrated.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from virality_model import prepare_features

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "eval_sample.csv"
AUC_TOLERANCE = 0.03   # sampling noise allowance for a 3,000-row slice
MAX_ECE = 0.05


def ece(y, p, bins=15):
    idx = np.clip(np.digitize(p, np.linspace(0, 1, bins + 1)) - 1, 0, bins - 1)
    return sum((idx == b).mean() * abs(p[idx == b].mean() - y[idx == b].mean())
               for b in range(bins) if (idx == b).any())


@pytest.fixture(scope="module")
def scored():
    from app import SERVICE
    df = pd.read_csv(FIXTURE)
    X = prepare_features(df)
    out = {}
    for name, head in SERVICE.heads.items():
        raw = head["model"].predict_proba(X)[:, 1]
        out[name] = (df[f"y_{name}"].to_numpy(), head["calibrate"](raw),
                     head["meta"]["test_metrics"], head["meta"]["followers_only_baseline"])
    return out


@pytest.mark.parametrize("head", ["reach", "rav"])
def test_auc_not_below_model_card(scored, head):
    y, p, card, _ = scored[head]
    assert roc_auc_score(y, p) >= card["roc_auc"] - AUC_TOLERANCE


@pytest.mark.parametrize("head", ["reach", "rav"])
def test_probabilities_calibrated(scored, head):
    y, p, _, _ = scored[head]
    assert 0 <= p.min() and p.max() <= 1
    assert ece(y, p) <= MAX_ECE


def test_rav_is_not_an_audience_shortcut(scored):
    """RAV must add signal beyond a followers-only model (the reach head need not)."""
    _, _, card, baseline = scored["rav"]
    assert card["roc_auc"] > baseline["roc_auc"]
