"""RAFA scoring agents and baseline models.

Each scoring agent returns (score, coverage): a raw score and a 0/1 indicator of
whether the agent had enough input to produce a usable score for that row.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

try:
    import xgboost as xgb
    HAS_XGB = True
except ImportError:  # smoke tests only; final runs must use XGBoost
    from sklearn.ensemble import HistGradientBoostingClassifier
    HAS_XGB = False

from .features import CTX_PREFIX


# ---------------------------------------------------------------- baselines
def fit_logistic(X, y, cfg, seed):
    m = LogisticRegression(C=cfg["C"], max_iter=cfg["max_iter"], class_weight="balanced",
                           random_state=seed)
    return m.fit(X, y)


def fit_random_forest(X, y, cfg, seed):
    m = RandomForestClassifier(n_estimators=cfg["n_estimators"],
                               min_samples_leaf=cfg["min_samples_leaf"],
                               max_features=cfg["max_features"], class_weight="balanced_subsample",
                               n_jobs=-1, random_state=seed)
    return m.fit(X, y)


# ------------------------------------------------- Supervised Fraud Scoring Agent
class SupervisedAgent:
    name = "supervised"

    def __init__(self, cfg, seed):
        self.cfg, self.seed = cfg, seed

    def fit(self, X, y, X_es, y_es):
        pos = max(1, int(y.sum()))
        spw = (len(y) - pos) / pos
        if HAS_XGB:
            c = self.cfg
            self.model = xgb.XGBClassifier(
                n_estimators=c["n_estimators"], learning_rate=c["learning_rate"],
                max_depth=c["max_depth"], subsample=c["subsample"],
                colsample_bytree=c["colsample_bytree"], min_child_weight=c["min_child_weight"],
                tree_method=c["tree_method"], scale_pos_weight=spw, eval_metric="aucpr",
                early_stopping_rounds=c["early_stopping_rounds"], random_state=self.seed,
                n_jobs=-1)
            # early stopping on val_a only; test data is never seen
            self.model.fit(X, y, eval_set=[(X_es, y_es)], verbose=False)
            self.best_iteration = int(self.model.best_iteration)
        else:
            self.model = HistGradientBoostingClassifier(
                max_iter=300, learning_rate=0.05, class_weight="balanced",
                random_state=self.seed)
            self.model.fit(X, y)
            self.best_iteration = None
        return self

    def score(self, X):
        s = self.model.predict_proba(X)[:, 1]
        return s, np.ones(len(X), dtype=int)

    def contributions(self, X) -> np.ndarray | None:
        """Exact TreeSHAP contributions from XGBoost (last column = bias)."""
        if not HAS_XGB:
            return None
        dm = xgb.DMatrix(X, feature_names=list(X.columns))
        return self.model.get_booster().predict(
            dm, pred_contribs=True, iteration_range=(0, self.best_iteration + 1))


# ----------------------------------------- Behavioural Anomaly Detection Agent
class AnomalyAgent:
    """Isolation Forest fitted on legitimate training transactions only.
    Its score measures departure from learned normal behaviour; it is not a
    fraud probability until calibrated."""
    name = "anomaly"

    def __init__(self, cfg, fusion_cfg, seed):
        self.cfg, self.min_cov, self.seed = cfg, fusion_cfg["min_feature_coverage"], seed

    def fit(self, X, y):
        # inputs: features at most 50% missing in training, so coverage is meaningful
        miss = X.isna().mean()
        self.cols = list(miss[miss <= 0.5].index)
        legit = X.loc[y == 0, self.cols]
        if len(legit) > self.cfg["max_train_rows"]:
            legit = legit.sample(self.cfg["max_train_rows"], random_state=self.seed)
        self.medians = legit.median()
        self.model = IsolationForest(n_estimators=self.cfg["n_estimators"],
                                     max_samples=self.cfg["max_samples"],
                                     random_state=self.seed, n_jobs=-1)
        self.model.fit(legit.fillna(self.medians).fillna(0.0))
        return self

    def score(self, X):
        present = X[self.cols].notna().mean(axis=1).to_numpy()
        cov = (present >= self.min_cov).astype(int)
        s = -self.model.score_samples(X[self.cols].fillna(self.medians).fillna(0.0))
        return s, cov


# ----------------------------------------------------------- rule-based signal
class RuleAgent:
    """Transparent risk rules with thresholds fixed from training data quantiles.
    Stands in for 'approved banking risk rules'; thresholds are reported."""
    name = "rules"

    def fit(self, train: pd.DataFrame):
        hist = train[train["_has_history"] == 1]
        self.t = {
            "amount_q99": float(train["_amount"].quantile(0.99)),
            "amt_z": 3.0,
            "burst_q99": float(hist[self._wcol(train, small=True)].quantile(0.99)) if len(hist) else np.inf,
            "since_prev_q01": float(hist[f"{CTX_PREFIX}ent_since_prev"].quantile(0.01)) if len(hist) else -np.inf,
        }
        self.has_balance = {"oldbalanceOrg", "newbalanceOrig"}.issubset(train.columns)
        return self

    @staticmethod
    def _wcol(df, small=True):
        cols = sorted([c for c in df.columns if c.startswith(f"{CTX_PREFIX}ent_cnt_w")],
                      key=lambda c: float(c.split("_w")[-1]))
        return cols[0] if small else cols[-1]

    def fired(self, df: pd.DataFrame) -> pd.DataFrame:
        t = self.t
        r = pd.DataFrame(index=df.index)
        r["large_amount"] = (df["_amount"] > t["amount_q99"]).astype(float)
        h = df["_has_history"] == 1
        r["amount_vs_history"] = np.where(h, (df[f"{CTX_PREFIX}ent_amt_z"] > t["amt_z"]), np.nan)
        r["burst_velocity"] = np.where(h, df[self._wcol(df)] > t["burst_q99"], np.nan)
        r["rapid_repeat"] = np.where(h, df[f"{CTX_PREFIX}ent_since_prev"] <= t["since_prev_q01"], np.nan)
        if self.has_balance:
            r["account_drained"] = ((df["oldbalanceOrg"] > 0) & (df["newbalanceOrig"] == 0)
                                    & (df["_amount"] > 0)).astype(float)
        return r.astype(float)

    def score(self, df: pd.DataFrame):
        f = self.fired(df)
        applicable = f.notna().sum(axis=1)
        s = f.mean(axis=1, skipna=True).fillna(0.0).to_numpy()
        cov = (applicable >= 2).astype(int).to_numpy()
        return s, cov


# ------------------------------------------------------------------ calibration
class Calibrator:
    """Isotonic map from raw agent score to fraud-risk evidence in [0, 1].
    Fitted on covered validation rows only."""

    def fit(self, s, y, cov=None):
        m = np.ones(len(s), bool) if cov is None else cov.astype(bool)
        self.iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        self.iso.fit(s[m], y[m])
        self.prior = float(np.mean(y))
        return self

    def __call__(self, s):
        return self.iso.predict(s)


def reliability(q, y, cov, region):
    """c_j(r): average precision of calibrated agent output on covered val_a rows,
    per history region r in {0, 1}. Normalised across agents later."""
    out = {}
    for r in (0, 1):
        m = cov.astype(bool) & (region == r)
        if m.sum() > 0 and 0 < y[m].sum() < m.sum():
            out[r] = float(average_precision_score(y[m], q[m]))
        else:
            ok = cov.astype(bool)
            out[r] = float(average_precision_score(y[ok], q[ok])) if 0 < y[ok].sum() < ok.sum() else 0.0
    return out
