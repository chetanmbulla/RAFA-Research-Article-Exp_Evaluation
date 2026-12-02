"""Risk Aggregation Agent and Policy Coordinator routing.

Simple fusion:          z_i = sum_j w_j q_ij / sum_j w_j   (missing q_ij -> training prior)
Confidence-aware:       w_ij = w_j * c_j(r_i) * m_ij
                        z_i  = sum_j w_ij q_ij / max(eps, sum_j w_ij)
Disagreement:           V_i  = sum_j w_ij (q_ij - z_i)^2 / max(eps, sum_j w_ij)
Global weights w_j are chosen on val_b by grid search over the simplex (max AP).
"""
from __future__ import annotations

import itertools

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve


def simplex_grid(k: int, step: float):
    n = int(round(1 / step))
    for combo in itertools.product(range(n + 1), repeat=k):
        if sum(combo) == n and any(combo):
            yield np.array(combo, dtype=float) / n


def fuse(Q, M, C, w, mode, prior, eps):
    """Q, M, C: (n, J) arrays of calibrated scores, coverage, reliability.
    Returns fused score z, usable flag, disagreement V."""
    if mode == "simple":
        Qf = np.where(M.astype(bool), Q, prior)
        z = (Qf * w).sum(1) / max(eps, w.sum())
        W = np.broadcast_to(w, Q.shape)
        usable = np.ones(len(Q), bool)
        Qd = Qf
    else:
        if mode == "confidence":
            W = w * C * M
        elif mode == "coverage_only":
            W = w * M
        elif mode == "reliability_only":
            W = w * C
        else:
            raise ValueError(mode)
        Qd = np.where(np.isnan(Q), 0.0, Q)
        den = W.sum(1)
        z = (W * Qd).sum(1) / np.maximum(eps, den)
        usable = den > eps
        # reliability_only ignores coverage: missing agent output uses the prior
        if mode == "reliability_only":
            Qd = np.where(M.astype(bool), Qd, prior)
            z = (W * Qd).sum(1) / np.maximum(eps, den)
    V = (W * (Qd - z[:, None]) ** 2).sum(1) / np.maximum(eps, W.sum(1))
    return z, usable, V


def search_weights(Q, M, C, y, mode, prior, step, eps):
    best, best_w = -1.0, None
    for w in simplex_grid(Q.shape[1], step):
        z, usable, _ = fuse(Q, M, C, w, mode, prior, eps)
        z = np.where(usable, z, prior)
        ap = average_precision_score(y, z)
        if ap > best:
            best, best_w = ap, w
    return best_w, best


def f1_threshold(y, s):
    """Threshold maximising F1 on validation data (val_b). Never fitted on test."""
    p, r, t = precision_recall_curve(y, s)
    f1 = np.where(p + r > 0, 2 * p * r / np.maximum(p + r, 1e-12), 0)[:-1]
    return float(t[int(np.argmax(f1))])


class Policy:
    """Maps fused risk to Low / Medium / High / Uncertain and a review flag.
    RAFA never blocks: High and Uncertain cases go to a human investigator."""

    def fit(self, z, usable, V, y, cfg):
        zu = z[usable]
        self.tau = f1_threshold(y[usable], zu)
        self.tau_med = min(self.tau, float(np.quantile(zu, 1 - cfg["medium_alert_rate"])))
        # Disagreement threshold from cases below the High threshold only: High cases go to review
        # anyway, and in confidence-aware fusion the largest disagreements are almost always High.
        below = usable & (z < self.tau)
        self.v_thr = float(np.quantile(V[below] if below.any() else V[usable], cfg["disagreement_quantile"]))
        return self

    def route(self, z, usable, V):
        cat = np.full(len(z), "Low", dtype=object)
        cat[z >= self.tau_med] = "Medium"
        cat[(V >= self.v_thr) & (z < self.tau)] = "Uncertain"
        cat[z >= self.tau] = "High"
        cat[~usable] = "Uncertain"
        review = np.isin(cat, ["High", "Uncertain"])
        return cat, review

    def as_dict(self):
        return {"tau_high": self.tau, "tau_medium": self.tau_med, "disagreement_threshold": self.v_thr}
