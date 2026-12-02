"""Dataset loading, validation and chronological splitting.

Every loader returns a standardised frame with these reserved columns:
  _time    decision-time ordering value (TransactionDT or PaySim step)
  _label   1 = fraud, 0 = legitimate
  _entity  account/card proxy used for point-in-time history
  _amount  transaction amount
  _dest    (optional) counterparty used for relationship features
All other columns are raw input features.
"""
from __future__ import annotations

import hashlib
import os

import numpy as np
import pandas as pd

RESERVED = ["_time", "_label", "_entity", "_amount", "_dest"]


def sha256_file(path: str, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def _downcast(df: pd.DataFrame) -> pd.DataFrame:
    for c in df.select_dtypes(include=["float64"]).columns:
        df[c] = df[c].astype("float32")
    for c in df.select_dtypes(include=["int64"]).columns:
        if c not in RESERVED:
            df[c] = pd.to_numeric(df[c], downcast="integer")
    return df


def _prefix(df: pd.DataFrame, frac):
    if not frac:
        return df
    df = df.sort_values("_time", kind="stable")
    return df.iloc[: int(len(df) * float(frac))].copy()


def load_ieee_cis(cfg: dict) -> tuple[pd.DataFrame, dict]:
    tx_path, id_path = cfg["transaction_csv"], cfg["identity_csv"]
    tx = pd.read_csv(tx_path)
    files = {tx_path: sha256_file(tx_path)}
    if id_path and os.path.exists(id_path):
        ident = pd.read_csv(id_path)
        files[id_path] = sha256_file(id_path)
        # Left join: transactions without identity rows are kept, with NaN identity fields.
        tx = tx.merge(ident, on="TransactionID", how="left")
    df = tx.rename(columns={"TransactionDT": "_time", "isFraud": "_label"})
    df["_amount"] = df["TransactionAmt"].astype("float64")
    # card1 + addr1 is a widely used, coarse account proxy for IEEE-CIS.
    df["_entity"] = df["card1"].astype("string").fillna("na") + "_" + \
        df["addr1"].astype("string").fillna("na")
    df = df.drop(columns=["TransactionID"])
    df = _prefix(_downcast(df), cfg.get("dev_prefix_frac"))
    return df, {"files": files, "raw_rows": int(len(tx))}


def load_paysim(cfg: dict) -> tuple[pd.DataFrame, dict]:
    path = cfg["csv"]
    raw = pd.read_csv(path)
    files = {path: sha256_file(path)}
    raw_rows = int(len(raw))
    if cfg.get("types"):
        raw = raw[raw["type"].isin(cfg["types"])].copy()
    df = raw.rename(columns={"step": "_time", "isFraud": "_label"})
    df["_amount"] = df["amount"].astype("float64")
    df["_entity"] = df["nameOrig"].astype("string")
    df["_dest"] = df["nameDest"].astype("string")
    # Balance-consistency features are computable at decision time from the record itself.
    df["errorBalanceOrig"] = df["oldbalanceOrg"] - df["amount"] - df["newbalanceOrig"]
    df["errorBalanceDest"] = df["oldbalanceDest"] + df["amount"] - df["newbalanceDest"]
    # isFlaggedFraud is the simulator's own rule output, not an input; names become entity keys.
    df = df.drop(columns=["isFlaggedFraud", "nameOrig", "nameDest"])
    if cfg.get("drop_balance_features"):
        # Leakage sensitivity check: PaySim balances are updated by the simulator in ways that
        # nearly reveal the label, so remove every balance column and the features derived from them.
        df = df.drop(columns=BALANCE_COLS)
    df = _prefix(_downcast(df), cfg.get("dev_prefix_frac"))
    return df, {"files": files, "raw_rows": raw_rows, "types_kept": cfg.get("types"),
                "balance_features_dropped": bool(cfg.get("drop_balance_features"))}


BALANCE_COLS = ["oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest",
                "errorBalanceOrig", "errorBalanceDest"]
LOADERS = {"ieee_cis": load_ieee_cis, "paysim": load_paysim}


def validate(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Data Quality and Context Agent, step 1: schema and required-field checks.
    Invalid rows go to an exception queue (counted, excluded from modelling)."""
    for col in ["_time", "_label", "_entity", "_amount"]:
        if col not in df.columns:
            raise ValueError(f"required column {col} missing")
    bad = df["_time"].isna() | df["_label"].isna() | df["_amount"].isna() | (df["_amount"] < 0)
    report = {"rows_in": int(len(df)), "exception_queue": int(bad.sum())}
    df = df.loc[~bad].copy()
    df["_label"] = df["_label"].astype(int)
    report["rows_valid"] = int(len(df))
    return df, report


def chronological_split(df: pd.DataFrame, fr: dict) -> tuple[dict, dict]:
    """Train / val_a / val_b / test by time. Rows sharing a boundary timestamp stay together."""
    df = df.sort_values("_time", kind="stable").reset_index(drop=True)
    t = df["_time"].to_numpy()
    n = len(df)
    q_train = t[min(n - 1, int(n * fr["train"]))]
    q_val = t[min(n - 1, int(n * (fr["train"] + fr["val"])))]
    train = df[t <= q_train]
    val = df[(t > q_train) & (t <= q_val)]
    test = df[t > q_val]
    tv = val["_time"].to_numpy()
    q_mid = tv[len(tv) // 2] if len(tv) else q_train
    val_a, val_b = val[tv <= q_mid], val[tv > q_mid]
    parts = {"train": train, "val_a": val_a, "val_b": val_b, "test": test}
    bounds = {"train_max_time": float(q_train), "val_a_max_time": float(q_mid),
              "val_b_max_time": float(q_val)}
    for name, p in parts.items():
        if len(p) == 0 or p["_label"].sum() == 0:
            raise ValueError(f"split '{name}' has no rows or no fraud cases; "
                             "use more data or adjust split fractions")
    return parts, bounds


def split_stats(parts: dict) -> list[dict]:
    rows = []
    for name, p in parts.items():
        n, f = len(p), int(p["_label"].sum())
        rows.append({"partition": name, "rows": n, "fraud": f,
                     "prevalence": f / n if n else np.nan,
                     "time_min": float(p["_time"].min()), "time_max": float(p["_time"].max())})
    return rows
