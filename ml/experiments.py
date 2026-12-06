"""Research experiments for the paper.

Run from the project root (needs the full dataset in data/):
    python ml/experiments.py

Writes research/results/experiments.json, which ml/figures.py and the paper use.

E1  Replicate the original notebook (random split, global target).
E2  Reach-confound audit: feature-group ablations + followers-only baselines,
    with paired bootstrap CIs for the AUC difference.
E3  Split-protocol audit: random vs user-disjoint vs temporal.
E4  Exposure-window bias of the label (hours_since_post).
E5  Reach-Adjusted Virality (RAV) target: learnability and ablations.
E6  Probability calibration: balanced-weight scores vs isotonic calibration.
"""

from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from common import (
    CATEGORICAL_FEATURES,
    EXPOSURE_BINS,
    EXPOSURE_LABELS,
    GROUPS,
    MODEL_FEATURES,
    RANDOM_STATE,
    ROOT,
    TARGET_QUANTILE,
    RavStrata,
    best_f1_threshold,
    classification_metrics,
    data_quality_report,
    features,
    global_target,
    load_dataset,
    paired_bootstrap_auc,
    split_grouped,
    split_random,
    split_temporal,
)

OUT = ROOT / "research" / "results" / "experiments.json"
PARAMS = dict(iterations=600, depth=7, learning_rate=0.06, l2_leaf_reg=5,
              loss_function="Logloss", eval_metric="AUC", random_seed=RANDOM_STATE,
              allow_writing_files=False, verbose=False, thread_count=-1)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def fit_catboost(X, y, Xes, yes, cols, balanced=True):
    m = CatBoostClassifier(**PARAMS, auto_class_weights="Balanced" if balanced else None)
    m.fit(X[cols], y, cat_features=[c for c in cols if c in CATEGORICAL_FEATURES],
          eval_set=(Xes[cols], yes), early_stopping_rounds=50)
    return m


def followers_logistic(X, y):
    lr = LogisticRegression(max_iter=1000)
    lr.fit(np.log1p(X[["followers"]]), y)
    return lambda Z: lr.predict_proba(np.log1p(Z[["followers"]]))[:, 1]


def run_protocol(X, y, tr, va, te, cols=MODEL_FEATURES, inner_es=False):
    """Fit on tr, choose threshold on va, evaluate on te.

    inner_es=False reproduces the notebook (early stopping AND threshold on va).
    inner_es=True  uses a 10% inner slice of tr for early stopping so va stays
                   clean for threshold selection / calibration.
    """
    if inner_es:
        rng = np.random.default_rng(RANDOM_STATE)
        es_mask = rng.random(len(tr)) < 0.10
        fit_idx, es_idx = tr[~es_mask], tr[es_mask]
    else:
        fit_idx, es_idx = tr, va
    m = fit_catboost(X.iloc[fit_idx], y.iloc[fit_idx], X.iloc[es_idx], y.iloc[es_idx], cols)
    pv = m.predict_proba(X.iloc[va][cols])[:, 1]
    pt = m.predict_proba(X.iloc[te][cols])[:, 1]
    thr = best_f1_threshold(y.iloc[va], pv)
    return m, pv, pt, classification_metrics(y.iloc[te], pt, thr)


def reliability(y, p, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    out = []
    for b in range(bins):
        mask = idx == b
        if mask.sum() >= 20:
            out.append({"mean_pred": float(p[mask].mean()), "observed": float(np.mean(y[mask])),
                        "n": int(mask.sum())})
    return out


def main():
    t0 = time.time()
    df = load_dataset()
    X = features(df)
    res = {"data_quality": data_quality_report(df)}
    log("data quality", res["data_quality"])

    # ---------------------------------------------------------- E1
    thr_full = float(df["viral_coefficient"].quantile(TARGET_QUANTILE))  # notebook did this
    y_g = global_target(df["viral_coefficient"], thr_full)
    tr, va, te = split_random(df, y_g)
    m_full, pv_full, pt_full, met = run_protocol(X, y_g, tr, va, te)
    res["E1_replication"] = {"viral_coefficient_threshold": thr_full, "test": met,
                             "best_iteration": int(m_full.get_best_iteration() + 1)}
    imp = sorted(zip(MODEL_FEATURES, m_full.get_feature_importance(), strict=False), key=lambda t: -t[1])
    res["E1_replication"]["feature_importance"] = [{"feature": f, "importance": float(v)}
                                                   for f, v in imp]
    log("E1", met)

    # ---------------------------------------------------------- E2 reach confound
    yte = y_g.iloc[te].to_numpy()
    ablation = {"All 19 features": met}
    p_followers = followers_logistic(X.iloc[tr], y_g.iloc[tr])
    pf_va, pf_te = p_followers(X.iloc[va]), p_followers(X.iloc[te])
    ablation["Followers only (logistic)"] = classification_metrics(
        yte, pf_te, best_f1_threshold(y_g.iloc[va], pf_va))
    preds = {"followers_logistic": pf_te}
    for gname, gcols in GROUPS.items():
        only = gcols
        without = [c for c in MODEL_FEATURES if c not in gcols]
        _, _, pt, m_only = run_protocol(X, y_g, tr, va, te, cols=only)
        ablation[f"Only {gname}"] = m_only
        _, _, pt2, m_wo = run_protocol(X, y_g, tr, va, te, cols=without)
        ablation[f"Without {gname}"] = m_wo
        if gname == "audience":
            preds["audience_only"] = pt
            preds["without_audience"] = pt2
        log("E2", gname, round(m_only["roc_auc"], 4), round(m_wo["roc_auc"], 4))
    res["E2_reach_confound"] = {
        "ablation": ablation,
        "bootstrap_full_vs_followers": paired_bootstrap_auc(yte, pt_full, pf_te),
        "bootstrap_full_vs_audience": paired_bootstrap_auc(yte, pt_full, preds["audience_only"]),
        "single_feature_auc": {
            c: float(__import__("sklearn.metrics", fromlist=["roc_auc_score"])
                     .roc_auc_score(y_g, X[c])) for c in
            ["followers", "follower_growth_rate", "verified", "account_age_days",
             "content_length", "num_hashtags", "toxicity_score", "hour_of_day"]},
        "viral_rate_by_follower_decile": [
            float(v) for v in y_g.groupby(pd.qcut(df["followers"], 10, labels=False)).mean()],
        "viral_rate_verified": {str(k): float(v) for k, v in y_g.groupby(df["verified"]).mean().items()},
        "viral_rate_by_platform": {k: float(v) for k, v in y_g.groupby(df["platform"]).mean().items()},
    }

    # ---------------------------------------------------------- E3 split protocols
    proto = {"Random (notebook)": met}
    splits = {"User-disjoint": split_grouped(df), "Temporal": split_temporal(df)}
    for name, (a, b, c) in splits.items():
        thr_tr = float(df["viral_coefficient"].iloc[a].quantile(TARGET_QUANTILE))
        y_s = global_target(df["viral_coefficient"], thr_tr)
        _, _, _, m = run_protocol(X, y_s, a, b, c, inner_es=True)
        m["viral_coefficient_threshold"] = thr_tr
        proto[name] = m
        log("E3", name, round(m["roc_auc"], 4))
    # repeat-user overlap under the random split
    users = df["user_id"].to_numpy()
    overlap = np.isin(users[te], users[tr]).mean()
    res["E3_split_protocols"] = {"results": proto,
                                 "random_split_test_rows_with_user_in_train": float(overlap)}

    # ---------------------------------------------------------- E4 exposure bias
    expo = pd.cut(df["hours_since_post"], EXPOSURE_BINS, labels=EXPOSURE_LABELS)
    g_tr, g_va, g_te = splits["User-disjoint"]
    rav = RavStrata().fit(df.iloc[g_tr])
    y_r = rav.target(df)
    res["E4_exposure_bias"] = {
        "global_rate_by_window": {str(k): float(v) for k, v in y_g.groupby(expo, observed=True).mean().items()},
        "rav_rate_by_window": {str(k): float(v) for k, v in y_r.groupby(expo, observed=True).mean().items()},
        "global_rate_by_follower_decile": res["E2_reach_confound"]["viral_rate_by_follower_decile"],
        "rav_rate_by_follower_decile": [
            float(v) for v in y_r.groupby(pd.qcut(df["followers"], 10, labels=False)).mean()],
        "global_rate_by_platform": res["E2_reach_confound"]["viral_rate_by_platform"],
        "rav_rate_by_platform": {k: float(v) for k, v in y_r.groupby(df["platform"]).mean().items()},
        "median_vc_by_window": {str(k): float(v) for k, v in
                                df["viral_coefficient"].groupby(expo, observed=True).median().items()},
    }
    log("E4 done")

    # ---------------------------------------------------------- E5 RAV target
    rav_res = {}
    m_rav, pv_rav, pt_rav, met_rav = run_protocol(X, y_r, g_tr, g_va, g_te, inner_es=True)
    rav_res["All 19 features"] = met_rav
    yr_te = y_r.iloc[g_te].to_numpy()
    pfr = followers_logistic(X.iloc[g_tr], y_r.iloc[g_tr])
    rav_res["Followers only (logistic)"] = classification_metrics(
        yr_te, pfr(X.iloc[g_te]), best_f1_threshold(y_r.iloc[g_va], pfr(X.iloc[g_va])))
    for gname in ["audience", "content", "sentiment", "timing"]:
        _, _, _, m_only = run_protocol(X, y_r, g_tr, g_va, g_te, cols=GROUPS[gname], inner_es=True)
        rav_res[f"Only {gname}"] = m_only
        log("E5", gname, round(m_only["roc_auc"], 4))
    controllable_free = [c for c in MODEL_FEATURES if c not in GROUPS["audience"]]
    _, _, pt_nr, m_nr = run_protocol(X, y_r, g_tr, g_va, g_te, cols=controllable_free, inner_es=True)
    rav_res["Without audience"] = m_nr
    imp = sorted(zip(MODEL_FEATURES, m_rav.get_feature_importance(), strict=False), key=lambda t: -t[1])
    res["E5_rav"] = {
        "ablation": rav_res,
        "bootstrap_full_vs_followers": paired_bootstrap_auc(yr_te, pt_rav, pfr(X.iloc[g_te])),
        "feature_importance": [{"feature": f, "importance": float(v)} for f, v in imp],
        "prevalence_train": float(y_r.iloc[g_tr].mean()),
        "strata": int(len(rav.thresholds)),
    }
    log("E5", met_rav)

    # ---------------------------------------------------------- E6 calibration
    calib = {}
    # global target, user-disjoint protocol
    thr_tr = proto["User-disjoint"]["viral_coefficient_threshold"]
    y_gg = global_target(df["viral_coefficient"], thr_tr)
    _, pv_g, pt_g, _ = run_protocol(X, y_gg, g_tr, g_va, g_te, inner_es=True)
    for name, (yv, pv, yt, pt) in {
        "reach": (y_gg.iloc[g_va].to_numpy(), pv_g, y_gg.iloc[g_te].to_numpy(), pt_g),
        "rav": (y_r.iloc[g_va].to_numpy(), pv_rav, yr_te, pt_rav),
    }.items():
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(pv, yv)
        pc = iso.predict(pt)
        calib[name] = {
            "raw": classification_metrics(yt, pt, best_f1_threshold(yv, pv)),
            "calibrated": classification_metrics(yt, pc, best_f1_threshold(yv, iso.predict(pv))),
            "reliability_raw": reliability(yt, pt),
            "reliability_calibrated": reliability(yt, pc),
        }
        log("E6", name, calib[name]["raw"]["ece"], "->", calib[name]["calibrated"]["ece"])
    res["E6_calibration"] = calib
    res["runtime_seconds"] = round(time.time() - t0, 1)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=2), encoding="utf-8")
    log("saved", OUT)


if __name__ == "__main__":
    main()
