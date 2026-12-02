"""Figures G1-G6 for the paper, drawn only from measured outputs (300 dpi PNG)."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import precision_recall_curve, roc_curve  # noqa: E402

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 300, "savefig.bbox": "tight"})
PALETTE = ["#4C72B0", "#55A868", "#C44E52", "#8172B2", "#CCB974", "#64B5CD", "#8C8C8C"]


def performance_bars(main, path, title):
    metrics = ["pr_auc", "roc_auc", "precision", "recall", "f1"]
    labels = ["PR-AUC", "ROC-AUC", "Precision", "Recall", "F1"]
    rows = main[main["pr_auc"].notna()]
    x = np.arange(len(metrics)); width = 0.8 / max(1, len(rows))
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    for i, (_, r) in enumerate(rows.iterrows()):
        ax.bar(x + i * width - 0.4 + width / 2, [r[m] for m in metrics], width,
               label=r["model"], color=PALETTE[i % len(PALETTE)])
    ax.set_xticks(x, labels); ax.set_ylim(0, 1.05); ax.set_ylabel("Score (test set)")
    ax.set_title(title); ax.legend(fontsize=7, ncol=3, frameon=False, loc="upper center",
                                   bbox_to_anchor=(0.5, -0.12))
    fig.savefig(path); plt.close(fig)


def pr_curves(y, scores: dict, path, title):
    fig, ax = plt.subplots(figsize=(3.6, 3.2))
    for i, (name, s) in enumerate(scores.items()):
        p, r, _ = precision_recall_curve(y, s)
        ax.step(r, p, where="post", lw=1.2, color=PALETTE[i % len(PALETTE)], label=name)
    ax.axhline(np.mean(y), ls=":", c="grey", lw=0.8, label=f"Prevalence ({np.mean(y):.4f})")
    ax.set_xlabel("Recall (fraud class)"); ax.set_ylabel("Precision"); ax.set_title(title)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.02); ax.legend(fontsize=6.5, frameon=False)
    fig.savefig(path); plt.close(fig)


def roc_curves(y, scores: dict, path, title):
    fig, ax = plt.subplots(figsize=(3.6, 3.2))
    for i, (name, s) in enumerate(scores.items()):
        f, t, _ = roc_curve(y, s)
        ax.plot(f, t, lw=1.2, color=PALETTE[i % len(PALETTE)], label=name)
    ax.plot([0, 1], [0, 1], ls=":", c="grey", lw=0.8, label="Random")
    ax.set_xlabel("False-positive rate"); ax.set_ylabel("True-positive rate"); ax.set_title(title)
    ax.legend(fontsize=6.5, frameon=False)
    fig.savefig(path); plt.close(fig)


def confusion(m: dict, path, title):
    cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
    fig, ax = plt.subplots(figsize=(3.0, 2.8))
    ax.imshow(np.log1p(cm), cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, f"{v:,}", ha="center", va="center",
                color="white" if np.log1p(v) > np.log1p(cm).max() / 2 else "black")
    ax.set_xticks([0, 1], ["Legitimate", "Fraud"]); ax.set_yticks([0, 1], ["Legitimate", "Fraud"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title(title)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.savefig(path); plt.close(fig)


def ablation(abl, path, title):
    fig, ax = plt.subplots(figsize=(5.0, 2.8))
    y = np.arange(len(abl))
    err = np.vstack([abl["pr_auc"] - abl["pr_auc_ci_low"], abl["pr_auc_ci_high"] - abl["pr_auc"]])
    ax.barh(y, abl["pr_auc"], xerr=np.clip(err, 0, None), color=PALETTE[0], capsize=2)
    ax.set_yticks(y, abl["variant"]); ax.invert_yaxis()
    ax.set_xlabel("PR-AUC (test, 95% block-bootstrap CI)"); ax.set_title(title)
    fig.savefig(path); plt.close(fig)


def robustness(rob, path, title):
    fig, ax = plt.subplots(figsize=(4.2, 3.0))
    for i, (name, g) in enumerate(rob.groupby("model", sort=False)):
        ax.plot(g["mask_rate"] * 100, g["pr_auc"], marker="o", ms=3, lw=1.2,
                color=PALETTE[i % len(PALETTE)], label=name)
    ax.set_xlabel("Input features masked at test time (%)"); ax.set_ylabel("PR-AUC (test)")
    ax.set_title(title); ax.legend(fontsize=7, frameon=False)
    fig.savefig(path); plt.close(fig)


def importance(imp, path, title):
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    ax.barh(imp["feature"][::-1], imp["mean_abs_shap"][::-1], color=PALETTE[0])
    ax.set_xlabel("Mean |SHAP| (log-odds)"); ax.set_title(title)
    fig.savefig(path); plt.close(fig)
