"""E7 - Optimizer's-curse audit of the what-if posting planner.

Run from the project root after ml/train.py:
    python ml/planner_audit.py

For a random sample of held-out (user-disjoint test) posts we score every
combination of the author-controllable levers (hour x day x media x hashtags)
with the deployed RAV model. Two questions:

1. How large a gain does an *ungated* planner promise?
2. Do posts whose actual settings the model rates as favourable really break
   out more often? We compare the model's predicted rate with the realised
   rate for the most- and least-favourable quintiles.

Writes research/results/planner_audit.json.
"""
from __future__ import annotations

import json
from itertools import product

import numpy as np
import pandas as pd

from common import RANDOM_STATE, RAW_FEATURES, ROOT, RavStrata, lever_evidence, load_dataset, split_grouped
from virality_model import ViralityService, prepare_features

GRID = {"hour_of_day": list(range(1, 24)), "day_of_week": list(range(7)),
        "media_type": ["Image", "Link", "Poll", "Text", "Video"],
        "num_hashtags": [0, 3, 7, 10]}
N_POSTS = 4000


def main():
    df = load_dataset()
    tr, va, te = split_grouped(df)
    y = RavStrata().fit(df.iloc[tr]).target(df)
    svc = ViralityService(ROOT / "backend" / "models")
    head = svc.heads["rav"]
    rng = np.random.default_rng(RANDOM_STATE)
    sample = rng.choice(te, size=N_POSTS, replace=False)
    combos = pd.DataFrame(list(product(*GRID.values())), columns=list(GRID))

    actual, mean_grid, best = [], [], []
    for start in range(0, N_POSTS, 40):
        rows = df.iloc[sample[start:start + 40]][RAW_FEATURES].reset_index(drop=True)
        own = head["calibrate"](head["model"].predict_proba(prepare_features(rows))[:, 1])
        big = rows.drop(columns=list(GRID)).merge(combos, how="cross")
        big["_post"] = np.repeat(np.arange(len(rows)), len(combos))
        p = head["calibrate"](head["model"].predict_proba(prepare_features(big))[:, 1])
        g = pd.Series(p).groupby(big["_post"].to_numpy())
        actual.extend(own)
        mean_grid.extend(g.mean().to_numpy())
        best.extend(g.max().to_numpy())
    actual, mean_grid, best = map(np.asarray, (actual, mean_grid, best))
    realised = y.iloc[sample].to_numpy()

    favour = actual - mean_grid
    q = pd.qcut(favour, 5, labels=False)
    top, bottom = q == 4, q == 0

    boot = []
    for _ in range(2000):
        i = rng.integers(0, N_POSTS, N_POSTS)
        t, b = top[i], bottom[i]
        boot.append(realised[i][t].mean() - realised[i][b].mean())
    res = {
        "n_posts": N_POSTS,
        "grid_size": int(len(combos)),
        "ungated_promised_gain_mean": float((best - actual).mean()),
        "ungated_promised_gain_median": float(np.median(best - actual)),
        "share_posts_promised_gain_over_5pts": float(((best - actual) > 0.05).mean()),
        "top_quintile": {"predicted": float(actual[top].mean()), "realised": float(realised[top].mean()),
                         "n": int(top.sum())},
        "bottom_quintile": {"predicted": float(actual[bottom].mean()), "realised": float(realised[bottom].mean()),
                            "n": int(bottom.sum())},
        "predicted_gap": float(actual[top].mean() - actual[bottom].mean()),
        "realised_gap": float(realised[top].mean() - realised[bottom].mean()),
        "realised_gap_ci": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
        "lever_evidence_p_values": {k: v["p_value"] for k, v in
                                    lever_evidence(df.iloc[tr], y.iloc[tr]).items()},
    }
    out = ROOT / "research" / "results" / "planner_audit.json"
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
