"""Evaluation metrics. Positive class = fraud (label 1).

PR-AUC is reported as average precision (sklearn.average_precision_score),
i.e. sum_n (R_n - R_{n-1}) P_n, not trapezoidal integration.
Undefined ratios (zero denominator) are returned as NaN and reported as such.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


def _div(a, b):
    return a / b if b > 0 else float("nan")


def threshold_metrics(y, pred):
    y, pred = np.asarray(y).astype(int), np.asarray(pred).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    tn = int(((pred == 0) & (y == 0)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    prec, rec = _div(tp, tp + fp), _div(tp, tp + fn)
    f1 = _div(2 * prec * rec, prec + rec) if not (np.isnan(prec) or np.isnan(rec)) else float("nan")
    return {"precision": prec, "recall": rec, "f1": f1, "fpr": _div(fp, fp + tn),
            "fnr": _div(fn, fn + tp), "alert_rate": _div(tp + fp, len(y)),
            "tp": tp, "fp": fp, "tn": tn, "fn": fn}


def ece(y, p, bins=10):
    """Expected calibration error with equal-width bins."""
    y, p = np.asarray(y), np.asarray(p)
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    total = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            total += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(total)


def full_metrics(y, score, threshold, prob=None):
    out = {"pr_auc": float(average_precision_score(y, score)),
           "roc_auc": float(roc_auc_score(y, score))}
    out.update(threshold_metrics(y, score >= threshold))
    if prob is not None:
        out["brier"] = float(brier_score_loss(y, prob))
        out["ece"] = ece(y, prob)
    return out


def block_bootstrap(y, score, threshold, reps, blocks, seed):
    """95% CIs by resampling contiguous time blocks of the (time-ordered) test set.
    Row-level resampling would understate uncertainty for time-correlated data."""
    rng = np.random.default_rng(seed)
    y, score = np.asarray(y), np.asarray(score)
    parts = np.array_split(np.arange(len(y)), blocks)
    stats = {"pr_auc": [], "roc_auc": [], "f1": []}
    for _ in range(reps):
        idx = np.concatenate([parts[i] for i in rng.integers(0, blocks, blocks)])
        yy, ss = y[idx], score[idx]
        if yy.sum() == 0 or yy.sum() == len(yy):
            continue
        stats["pr_auc"].append(average_precision_score(yy, ss))
        stats["roc_auc"].append(roc_auc_score(yy, ss))
        stats["f1"].append(threshold_metrics(yy, ss >= threshold)["f1"])
    ci = {}
    for k, v in stats.items():
        v = np.array([x for x in v if not np.isnan(x)])
        ci[f"{k}_ci_low"] = float(np.percentile(v, 2.5)) if len(v) else float("nan")
        ci[f"{k}_ci_high"] = float(np.percentile(v, 97.5)) if len(v) else float("nan")
    ci["bootstrap_valid_reps"] = len(stats["pr_auc"])
    return ci
