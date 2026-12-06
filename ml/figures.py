"""Render the paper figures from research/results/*.json.

    python ml/figures.py
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

from common import EXPOSURE_LABELS, ROOT  # noqa: E402

RES = json.loads((ROOT / "research/results/experiments.json").read_text())
AUDIT = json.loads((ROOT / "research/results/planner_audit.json").read_text())
CARD = json.loads((ROOT / "backend/models/model_card.json").read_text())
OUT = ROOT / "research" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9.5, "axes.edgecolor": "#bbbbbb",
    "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.titlesize": 10.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "legend.frameon": False, "savefig.dpi": 220, "savefig.bbox": "tight",
})


def save(fig, name):
    fig.savefig(OUT / name)
    plt.close(fig)
    print("wrote", name)


# ---------------------------------------------------------------- Fig 2 reach confound
def fig_reach_confound():
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.4, 3.6), gridspec_kw={"width_ratios": [1, 1.15], "wspace": 0.62})
    e4 = RES["E4_exposure_bias"]
    dec = list(range(1, 11))
    a.plot(dec, e4["global_rate_by_follower_decile"], color=BLUE, lw=2, marker="o", ms=5, label="Original label")
    a.plot(dec, e4["rav_rate_by_follower_decile"], color=ORANGE, lw=2, marker="s", ms=5, label="RAV label")
    a.set_xticks(dec)
    a.set_xlabel("Follower-count decile (1 = smallest accounts)")
    a.set_ylabel("Share of posts labelled viral")
    a.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    a.set_title("(a) Label rate vs audience size")
    a.legend(loc="upper left")
    a.text(9.6, e4["global_rate_by_follower_decile"][-1], "83%", ha="right", va="center", color=INK, fontsize=8.5)
    a.text(1, e4["global_rate_by_follower_decile"][0] + 0.04, "0.2%", ha="center", color=INK, fontsize=8.5)

    abl = RES["E2_reach_confound"]["ablation"]
    order = ["All 19 features", "Followers only (logistic)", "Only audience", "Without audience",
             "Only platform", "Only content", "Only sentiment", "Only timing"]
    vals = [abl[k]["roc_auc"] for k in order]
    names = [k.replace(" (logistic)", "\n(1 feature, logistic)") for k in order]
    colors = [BLUE if k in ("All 19 features", "Followers only (logistic)", "Only audience") else "#9dc8f7"
              for k in order]
    y = range(len(order))[::-1]
    b.barh(list(y), [v - 0.5 for v in vals], left=0.5, color=colors, height=0.62)
    for yi, v in zip(y, vals, strict=True):
        b.text(v + 0.006, yi, f"{v:.3f}", va="center", fontsize=8.5, color=INK)
    b.set_yticks(list(y))
    b.set_yticklabels(names, fontsize=8.5)
    b.set_xlim(0.5, 0.93)
    b.axvline(0.5, color=MUTED, lw=1)
    b.set_xlabel("Test ROC-AUC (0.5 = chance)")
    b.set_title("(b) Feature-group ablation, original label")
    b.grid(axis="y", visible=False)
    save(fig, "fig2_reach_confound.png")


# ---------------------------------------------------------------- Fig 3 exposure bias
def fig_exposure():
    e4 = RES["E4_exposure_bias"]
    fig, ax = plt.subplots(figsize=(5.6, 3.1))
    x = range(len(EXPOSURE_LABELS))
    g = [e4["global_rate_by_window"][k] for k in EXPOSURE_LABELS]
    r = [e4["rav_rate_by_window"][k] for k in EXPOSURE_LABELS]
    ax.plot(list(x), g, color=BLUE, lw=2, marker="o", ms=5, label="Original label")
    ax.plot(list(x), r, color=ORANGE, lw=2, marker="s", ms=5, label="RAV label")
    for xi, v in zip(x, g, strict=True):
        ax.text(xi, v + 0.015, f"{v:.0%}", ha="center", fontsize=8.5, color=INK)
    ax.set_xticks(list(x))
    ax.set_xticklabels(EXPOSURE_LABELS)
    ax.set_xlabel("Hours between posting and measurement (hours_since_post)")
    ax.set_ylabel("Share labelled viral")
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_ylim(0, 0.52)
    ax.legend(loc="upper right")
    ax.set_title("Measurement-window bias of the label")
    save(fig, "fig3_exposure_bias.png")


# ---------------------------------------------------------------- Fig 4 calibration
def fig_calibration():
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.5), sharey=True)
    for ax, head, title in zip(axes, ["reach", "rav"], ["(a) Original label", "(b) RAV label"], strict=True):
        c = RES["E6_calibration"][head]
        ax.plot([0, 1], [0, 1], color=MUTED, lw=1, ls="--", label="Perfect calibration")
        raw, cal = c["reliability_raw"], c["reliability_calibrated"]
        ax.plot([p["mean_pred"] for p in raw], [p["observed"] for p in raw], color=BLUE, lw=2, marker="o", ms=5,
                label=f"Balanced weights (ECE {c['raw']['ece']:.3f})")
        ax.plot([p["mean_pred"] for p in cal], [p["observed"] for p in cal], color=ORANGE, lw=2, marker="s", ms=5,
                label=f"+ isotonic (ECE {c['calibrated']['ece']:.3f})")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel("Predicted probability")
        ax.set_title(title)
        ax.legend(loc="upper left", fontsize=8)
    axes[0].set_ylabel("Observed frequency")
    save(fig, "fig4_calibration.png")


# ---------------------------------------------------------------- Fig 5 planner audit
def fig_planner():
    fig, ax = plt.subplots(figsize=(5.6, 3.0))
    groups = ["Least favourable\nsettings (bottom 20%)", "Most favourable\nsettings (top 20%)"]
    pred = [AUDIT["bottom_quintile"]["predicted"], AUDIT["top_quintile"]["predicted"]]
    real = [AUDIT["bottom_quintile"]["realised"], AUDIT["top_quintile"]["realised"]]
    x = [0, 1]
    ax.plot(x, pred, color=BLUE, lw=2, marker="o", ms=7, label="Model-predicted breakout rate")
    ax.plot(x, real, color=ORANGE, lw=2, marker="s", ms=7, label="Realised breakout rate")
    for xi, p, r in zip(x, pred, real, strict=True):
        ax.text(xi + 0.04, p, f"{p:.1%}", va="center", fontsize=8.5, color=INK)
        ax.text(xi + 0.04, r - 0.004, f"{r:.1%}", va="center", fontsize=8.5, color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels(groups)
    ax.set_xlim(-0.3, 1.45)
    ax.set_ylim(0.19, 0.29)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    lo, hi = AUDIT["realised_gap_ci"]
    ax.set_title("Optimizer's curse in the what-if planner")
    ax.text(0.5, 0.198, f"Predicted gap {AUDIT['predicted_gap'] * 100:+.1f} pts; realised "
            f"{AUDIT['realised_gap'] * 100:+.1f} pts (95% CI {lo * 100:+.1f} to {hi * 100:+.1f})",
            ha="center", fontsize=8.3, color=MUTED)
    ax.legend(loc="upper left", fontsize=8.3)
    save(fig, "fig5_planner_audit.png")


# ---------------------------------------------------------------- diagrams
def box(ax, x, y, w, h, title, sub="", fc="#eaf3fd", ec=BLUE):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=fc, ec=ec, lw=1.3))
    lines = sub.count("\n") + 1 if sub else 0
    ax.text(x + w / 2, y + h - 0.28, title, ha="center", va="center",
            fontsize=9.2, fontweight="bold", color=INK) if sub else ax.text(
        x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=9.2, fontweight="bold", color=INK)
    if sub:
        ax.text(x + w / 2, y + h - 0.5 - 0.12 * lines, sub, ha="center", va="center", fontsize=7.6,
                color=MUTED, linespacing=1.35)


def arrow(ax, x1, y1, x2, y2, label="", color=MUTED):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=1.3, shrinkA=2, shrinkB=2))
    if label:
        ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.14, label, ha="center", fontsize=7.6, color=MUTED)


def fig_architecture():
    fig, ax = plt.subplots(figsize=(9.6, 4.2))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 5.4)
    ax.axis("off")
    ax.add_patch(FancyBboxPatch((2.75, 2.35), 8.9, 2.75, boxstyle="round,pad=0.02,rounding_size=0.1",
                                fc="#fafbfd", ec="#c9d3df", lw=1, ls="--"))
    ax.text(2.95, 4.85, "Docker Compose network  (docker compose up --build)", fontsize=8.2, color=MUTED)
    box(ax, 0.2, 3.1, 2.2, 1.1, "Browser", "localhost:4200")
    box(ax, 3.2, 3.1, 3.0, 1.1, "frontend container", "nginx: Angular 22 build\n+ /api reverse proxy")
    box(ax, 7.3, 3.1, 4.1, 1.1, "backend container", "gunicorn + Flask 3.1 API\n/predict  /plan  /model-card")
    box(ax, 7.3, 0.35, 4.1, 1.35, "Pickle-free model artifacts", "reach_model.cbm, rav_model.cbm,\nmodel_card.json (schema, isotonic\ncurves, thresholds, evidence)",
        fc="#fff4ec", ec=ORANGE)
    box(ax, 0.2, 0.35, 5.6, 1.35, "Offline research pipeline (ml/)", "train.py: user-disjoint split, RAV target, isotonic\nexperiments.py, planner_audit.py, figures.py",
        fc="#f3f3f3", ec="#9a9a9a")
    arrow(ax, 2.4, 3.65, 3.2, 3.65, "HTTP")
    arrow(ax, 6.2, 3.65, 7.3, 3.65, "/api/*")
    arrow(ax, 9.35, 1.7, 9.35, 3.1)
    ax.text(9.5, 2.45, "loaded at start-up", fontsize=7.6, color=MUTED)
    arrow(ax, 5.8, 1.0, 7.3, 1.0, "writes")
    save(fig, "fig1_architecture.png")


def fig_ci():
    fig, ax = plt.subplots(figsize=(9.6, 2.7))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 3.2)
    ax.axis("off")
    box(ax, 0.1, 1.1, 1.8, 1.0, "git push / PR", "branch main")
    box(ax, 2.6, 2.0, 3.5, 1.05, "backend job", "ruff lint, pytest: API,\nfeatures, ML quality gate")
    box(ax, 2.6, 0.15, 3.5, 1.05, "frontend job", "npm ci, Vitest unit tests,\nproduction ng build")
    box(ax, 6.9, 1.1, 3.0, 1.0, "docker job", "compose build + up --wait,\ncurl smoke tests via nginx")
    box(ax, 10.5, 1.1, 1.4, 1.0, "green ✓", "", fc="#edf8f1", ec="#0f8a3c")
    arrow(ax, 1.9, 1.6, 2.6, 2.5)
    arrow(ax, 1.9, 1.6, 2.6, 0.7)
    arrow(ax, 6.1, 2.5, 6.9, 1.7)
    arrow(ax, 6.1, 0.7, 6.9, 1.5)
    arrow(ax, 9.9, 1.6, 10.5, 1.6)
    save(fig, "fig6_ci_pipeline.png")


if __name__ == "__main__":
    fig_architecture()
    fig_reach_confound()
    fig_exposure()
    fig_calibration()
    fig_planner()
    fig_ci()
