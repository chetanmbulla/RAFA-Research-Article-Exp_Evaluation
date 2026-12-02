"""Data Quality and Context Agent, step 2: point-in-time features and preprocessing.

Point-in-time rule: a feature for transaction i uses only rows ordered before i
(earlier time, or same time but earlier in file order). Features are computed on
the full time-sorted frame before splitting, which mirrors deployment: test-period
transactions may use history from the training period, never the reverse.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

CTX_PREFIX = "ctx_"


def _key_features(df: pd.DataFrame, key: str, windows: list, tag: str) -> pd.DataFrame:
    """Vectorised prior-history features for one key column."""
    n = len(df)
    codes = pd.factorize(df[key].astype("string").fillna("__missing__"))[0].astype(np.int64)
    t = df["_time"].to_numpy(dtype=np.float64)
    amt = df["_amount"].to_numpy(dtype=np.float64)
    order = np.lexsort((np.arange(n), t, codes))  # by key, then time, then file order
    c_s, t_s, a_s = codes[order], t[order], amt[order]

    # position within each key group = number of strictly earlier rows for that key
    starts = np.r_[0, np.flatnonzero(np.diff(c_s)) + 1]
    group_start = np.repeat(starts, np.diff(np.r_[starts, n]))
    prior_cnt = np.arange(n) - group_start

    prev_t = np.r_[np.nan, t_s[:-1]]
    since_prev = np.where(prior_cnt > 0, t_s - prev_t, np.nan)

    # prior mean / std of amount via cumulative sums excluding the current row
    cs = np.cumsum(a_s)
    cs2 = np.cumsum(a_s ** 2)
    base = np.where(group_start > 0, cs[group_start - 1], 0.0)
    base2 = np.where(group_start > 0, cs2[group_start - 1], 0.0)
    s_prior = cs - a_s - base
    s2_prior = cs2 - a_s ** 2 - base2
    with np.errstate(invalid="ignore", divide="ignore"):
        mean_prior = np.where(prior_cnt > 0, s_prior / prior_cnt, np.nan)
        var_prior = np.where(prior_cnt > 1, s2_prior / prior_cnt - mean_prior ** 2, np.nan)
        std_prior = np.sqrt(np.clip(var_prior, 0, None))
        amt_z = (a_s - mean_prior) / (std_prior + 1e-6)
        amt_ratio = a_s / (mean_prior + 1e-6)

    out = {
        f"{CTX_PREFIX}{tag}_prior_cnt": prior_cnt.astype(np.float32),
        f"{CTX_PREFIX}{tag}_since_prev": since_prev.astype(np.float32),
        f"{CTX_PREFIX}{tag}_amt_mean_prior": mean_prior.astype(np.float32),
        f"{CTX_PREFIX}{tag}_amt_z": amt_z.astype(np.float32),
        f"{CTX_PREFIX}{tag}_amt_ratio": amt_ratio.astype(np.float32),
    }
    # counts of earlier rows for the same key inside a trailing time window
    span = (t.max() - t.min()) + max(windows) + 1.0
    comp = c_s.astype(np.float64) * span + (t_s - t.min())
    for w in windows:
        left = np.searchsorted(comp, comp - w, side="left")
        cnt = np.arange(n) - np.maximum(left, group_start)
        out[f"{CTX_PREFIX}{tag}_cnt_w{int(w)}"] = cnt.astype(np.float32)

    res = pd.DataFrame(out)
    inv = np.empty(n, dtype=np.int64)
    inv[order] = np.arange(n)
    return res.iloc[inv].reset_index(drop=True)


def add_context_features(df: pd.DataFrame, windows: list) -> pd.DataFrame:
    df = df.sort_values("_time", kind="stable").reset_index(drop=True)
    blocks = [df, _key_features(df, "_entity", windows, "ent")]
    if "_dest" in df.columns:
        blocks.append(_key_features(df, "_dest", windows, "dst"))
    out = pd.concat(blocks, axis=1)
    out["_has_history"] = (out[f"{CTX_PREFIX}ent_prior_cnt"] > 0).astype(int)
    return out


class Preprocessor:
    """Fit on training rows only; applied unchanged to validation and test."""

    def fit(self, train: pd.DataFrame):
        feats = [c for c in train.columns if c not in
                 ("_time", "_label", "_entity", "_dest", "_has_history")]
        self.cat_cols = list(train[feats].select_dtypes(
            include=["object", "string", "category"]).columns)
        self.num_cols = [c for c in feats if c not in self.cat_cols]
        self.categories = {c: pd.Index(train[c].astype("string").dropna().unique())
                           for c in self.cat_cols}
        self.freq = {c: train[c].astype("string").value_counts(normalize=True)
                     for c in self.cat_cols}
        self.features = self.num_cols + self.cat_cols
        tree = self.transform_tree(train)
        self.medians = tree.median(numeric_only=True)
        lin = self._linear_raw(train)
        self.lin_mean = lin.mean()
        self.lin_std = lin.std().replace(0, 1.0).fillna(1.0)
        return self

    def transform_tree(self, df: pd.DataFrame) -> pd.DataFrame:
        """Numeric + integer-coded categoricals; NaN kept (XGBoost handles it).
        Unseen categories -> -1."""
        out = df[self.num_cols].astype("float32").copy()
        for c in self.cat_cols:
            s = df[c].astype("string")
            codes = self.categories[c].get_indexer(s.fillna("__nan__")).astype("float32")
            codes[s.isna().to_numpy()] = np.nan
            out[c] = codes
        return out[self.features]

    def _linear_raw(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df[self.num_cols].astype("float64").copy()
        for c in self.cat_cols:  # frequency encoding keeps LR compact
            out[c] = df[c].astype("string").map(self.freq[c]).astype("float64").fillna(0.0)
        out = out.replace([np.inf, -np.inf], np.nan)
        return out

    def transform_linear(self, df: pd.DataFrame) -> pd.DataFrame:
        # train-mean imputation, then standardisation with train statistics
        out = self._linear_raw(df).fillna(self.lin_mean)
        return ((out - self.lin_mean) / self.lin_std).fillna(0.0).astype("float32")

    def transform_rf(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.transform_tree(df).replace([np.inf, -np.inf], np.nan).fillna(-999.0)
