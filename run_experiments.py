"""Run the RAFA experiments end to end.

    python run_experiments.py --config config.yaml [--datasets ieee_cis paysim paysim_no_balance]

Outputs per dataset in results/<dataset>/: CSV tables, figures/*.png,
evidence_records.jsonl, summaries.jsonl and run_manifest.json.
Every number in the paper should be copied from these files.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import yaml
from sklearn.isotonic import IsotonicRegression

from rafa import plots
from rafa.agents import (HAS_XGB, AnomalyAgent, Calibrator, RuleAgent, SupervisedAgent,
                         fit_logistic, fit_random_forest, reliability)
from rafa.data import LOADERS, chronological_split, split_stats, validate
from rafa.evaluate import block_bootstrap, full_metrics, threshold_metrics
from rafa.explain import (evidence_records, global_importance, llm_summary, template_summary,
                          validate_summary)
from rafa.features import CTX_PREFIX, Preprocessor, add_context_features
from rafa.fusion import Policy, f1_threshold, fuse, search_weights

AGENTS = ["supervised", "anomaly", "rules"]


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def calibrate_prob(s_val, y_val, s_test):
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(s_val, y_val)
    return iso.predict(s_test)


class AgentBank:
    """Holds fitted agents and turns a partition into (Q, M, C) matrices."""

    def __init__(self, sup, anom, rules, cals, rel):
        self.sup, self.anom, self.rules, self.cals, self.rel = sup, anom, rules, cals, rel

    def raw(self, X, frame):
        return {"supervised": self.sup.score(X), "anomaly": self.anom.score(X),
                "rules": self.rules.score(frame)}

    def matrices(self, X, frame):
        raw = self.raw(X, frame)
        region = frame["_has_history"].to_numpy()
        Q, M, C = [], [], []
        for a in AGENTS:
            s, m = raw[a]
            q = self.cals[a](s).astype(float)
            q[m == 0] = np.nan
            Q.append(q); M.append(m)
            C.append(np.where(region == 1, self.rel[a][1], self.rel[a][0]))
        return np.column_stack(Q), np.column_stack(M), np.column_stack(C), raw


def run_dataset(name, dcfg, cfg):
    seed = cfg["seed"]
    np.random.seed(seed)
    out = Path(cfg["output_dir"]) / name
    fig = out / "figures"
    fig.mkdir(parents=True, exist_ok=True)
    manifest = {"dataset": name, "config": cfg, "dataset_config": dcfg}
    timings = {}

    log(f"{name}: loading")
    df, src = LOADERS[dcfg.get("loader", name)](dcfg)
    manifest["source"] = src
    df, vrep = validate(df)
    manifest["validation"] = vrep
    log(f"{name}: {vrep['rows_valid']:,} valid rows, {vrep['exception_queue']:,} to exception queue")

    t0 = time.perf_counter()
    df = add_context_features(df, dcfg["windows"])
    timings["context_features_s"] = time.perf_counter() - t0
    parts, bounds = chronological_split(df, cfg["split"])
    del df
    stats = pd.DataFrame(split_stats(parts))
    stats.to_csv(out / "split_stats.csv", index=False)
    manifest["split_boundaries"] = bounds
    log(f"{name}: splits\n{stats.to_string(index=False)}")

    pre = Preprocessor().fit(parts["train"])
    manifest["features"] = {"numeric": pre.num_cols, "categorical": pre.cat_cols}
    X = {k: pre.transform_tree(v) for k, v in parts.items()}
    y = {k: v["_label"].to_numpy() for k, v in parts.items()}
    prior = float(y["train"].mean())

    # ------------------------------------------------------------- baselines
    scores, models_time = {}, {}
    log(f"{name}: logistic regression")
    t0 = time.perf_counter()
    lr = fit_logistic(pre.transform_linear(parts["train"]), y["train"],
                      cfg["models"]["logistic_regression"], seed)
    models_time["Logistic Regression"] = time.perf_counter() - t0
    scores["Logistic Regression"] = {k: lr.predict_proba(pre.transform_linear(parts[k]))[:, 1]
                                     for k in ("val_b", "test")}

    log(f"{name}: random forest")
    t0 = time.perf_counter()
    rf = fit_random_forest(pre.transform_rf(parts["train"]), y["train"],
                           cfg["models"]["random_forest"], seed)
    models_time["Random Forest"] = time.perf_counter() - t0
    scores["Random Forest"] = {k: rf.predict_proba(pre.transform_rf(parts[k]))[:, 1]
                               for k in ("val_b", "test")}

    log(f"{name}: supervised agent (XGBoost={HAS_XGB})")
    t0 = time.perf_counter()
    sup = SupervisedAgent(cfg["models"]["xgboost"], seed).fit(
        X["train"], y["train"], X["val_a"], y["val_a"])
    models_time["XGBoost (A: supervised agent)"] = time.perf_counter() - t0
    manifest["xgboost_best_iteration"] = sup.best_iteration

    # ---------------------------------------------------------------- agents
    log(f"{name}: anomaly and rule agents")
    t0 = time.perf_counter()
    anom = AnomalyAgent(cfg["models"]["isolation_forest"], cfg["fusion"], seed).fit(
        X["train"], y["train"])
    models_time["Isolation Forest (anomaly agent)"] = time.perf_counter() - t0
    rules = RuleAgent().fit(parts["train"])
    manifest["rule_thresholds"] = rules.t

    tmp = AgentBank(sup, anom, rules, None, None)
    raw_a = tmp.raw(X["val_a"], parts["val_a"])
    cals, rel = {}, {}
    region_a = parts["val_a"]["_has_history"].to_numpy()
    for a in AGENTS:
        s, m = raw_a[a]
        cals[a] = Calibrator().fit(s, y["val_a"], m)
        rel[a] = reliability(cals[a](s), y["val_a"], m, region_a)
    for r in (0, 1):  # normalise reliability across agents within each region
        mx = max(rel[a][r] for a in AGENTS) or 1.0
        for a in AGENTS:
            rel[a][r] = rel[a][r] / mx
    manifest["agent_reliability"] = {a: {"no_history": rel[a][0], "history": rel[a][1]} for a in AGENTS}
    manifest["agent_coverage_val_a"] = {a: float(np.mean(raw_a[a][1])) for a in AGENTS}
    bank = AgentBank(sup, anom, rules, cals, rel)

    mats = {k: bank.matrices(X[k], parts[k]) for k in ("val_b", "test")}
    scores["XGBoost (A: supervised agent)"] = {k: mats[k][3]["supervised"][0] for k in mats}
    scores["Anomaly agent alone"] = {k: mats[k][3]["anomaly"][0] for k in mats}
    scores["Rule signal alone"] = {k: mats[k][3]["rules"][0] for k in mats}

    # ---------------------------------------------------------- fusion configs
    fusion_cfgs = {
        "B: Supervised + anomaly (simple fusion)": ([0, 1], "simple"),
        "C: All signals (simple fusion)": ([0, 1, 2], "simple"),
        "D: All signals (confidence-aware fusion)": ([0, 1, 2], "confidence"),
        "D without anomaly agent": ([0, 2], "confidence"),
        "D without rule signal": ([0, 1], "confidence"),
        "D coverage mask only (no reliability)": ([0, 1, 2], "coverage_only"),
        "D reliability only (no coverage mask)": ([0, 1, 2], "reliability_only"),
    }
    fused, weights = {}, {}
    eps, step = cfg["fusion"]["eps"], cfg["fusion"]["grid_step"]
    for cname, (idx, mode) in fusion_cfgs.items():
        Qb, Mb, Cb, _ = mats["val_b"]
        w, ap = search_weights(Qb[:, idx], Mb[:, idx], Cb[:, idx], y["val_b"], mode, prior, step, eps)
        weights[cname] = {"agents": [AGENTS[i] for i in idx], "weights": w.tolist(),
                          "mode": mode, "val_b_pr_auc": ap}
        fused[cname] = {}
        for k in ("val_b", "test"):
            Q, M, C, _ = mats[k]
            z, usable, V = fuse(Q[:, idx], M[:, idx], C[:, idx], w, mode, prior, eps)
            fused[cname][k] = (np.where(usable, z, prior), usable, V)
        scores[cname] = {k: fused[cname][k][0] for k in ("val_b", "test")}
    manifest["fusion_weights"] = weights

    # ---------------------------------------------------- main results table
    # Rules have a natural decision point: an alert when at least one rule fires (raw score > 0).
    # An F1-maximising threshold on such a weak, mostly-zero signal can flag every transaction.
    fixed_thresholds = {"Rule signal alone": float(np.nextafter(0.0, 1.0))}

    def evaluate(model):
        sv, st = scores[model]["val_b"], scores[model]["test"]
        thr = fixed_thresholds.get(model)
        if thr is None:
            thr = f1_threshold(y["val_b"], sv)
        prob = calibrate_prob(sv, y["val_b"], st)
        m = full_metrics(y["test"], st, thr, prob)
        m.update(block_bootstrap(y["test"], st, thr, cfg["evaluation"]["bootstrap_reps"],
                                 cfg["evaluation"]["bootstrap_blocks"], seed))
        return {"model": model, "threshold_val_b": thr, **m}

    main_models = ["Logistic Regression", "Random Forest", "XGBoost (A: supervised agent)",
                   "Anomaly agent alone", "Rule signal alone",
                   "B: Supervised + anomaly (simple fusion)", "C: All signals (simple fusion)",
                   "D: All signals (confidence-aware fusion)"]
    log(f"{name}: evaluating")
    rows = [evaluate(m) for m in main_models]

    # E: D + Policy Coordinator routing (High or Uncertain -> human review)
    D = "D: All signals (confidence-aware fusion)"
    pol = Policy().fit(*fused[D]["val_b"], y["val_b"], cfg["policy"])
    cat, review = pol.route(*fused[D]["test"])
    e = {"model": "E: D + policy routing (High or Uncertain to review)", "pr_auc": np.nan,
         "roc_auc": np.nan, **threshold_metrics(y["test"], review)}
    rows.append(e)
    main = pd.DataFrame(rows)
    for mname, secs in models_time.items():
        main.loc[main["model"] == mname, "train_time_s"] = secs
    main.to_csv(out / "main_results.csv", index=False)
    manifest["policy"] = pol.as_dict()

    routing = pd.DataFrame({"category": cat, "fraud": y["test"]}).groupby("category").agg(
        transactions=("fraud", "size"), fraud=("fraud", "sum"))
    routing["share_of_transactions"] = routing["transactions"] / routing["transactions"].sum()
    routing["share_of_all_fraud"] = routing["fraud"] / max(1, y["test"].sum())
    routing["fraud_rate"] = routing["fraud"] / routing["transactions"]
    routing.to_csv(out / "policy_routing.csv")

    abl_names = [D, "D without anomaly agent", "D without rule signal",
                 "D coverage mask only (no reliability)", "D reliability only (no coverage mask)",
                 "C: All signals (simple fusion)"]
    abl = pd.DataFrame([evaluate(m) for m in abl_names]).rename(columns={"model": "variant"})
    abl.to_csv(out / "ablation.csv", index=False)

    # ------------------------------------------------------------ robustness
    log(f"{name}: robustness (test-time feature masking)")
    rng = np.random.default_rng(seed)
    raw_cols = [c for c in pre.features if not c.startswith(CTX_PREFIX)]
    rob = []
    for rate in cfg["evaluation"]["robustness_mask_rates"]:
        Xm = X["test"].copy()
        if rate > 0:
            mask = rng.random((len(Xm), len(raw_cols))) < rate
            vals = Xm[raw_cols].to_numpy(dtype="float32", copy=True)
            vals[mask] = np.nan
            Xm[raw_cols] = vals
        Q, M, C, raw = bank.matrices(Xm, parts["test"])
        rob.append({"model": "XGBoost (A)", "mask_rate": rate,
                    "pr_auc": full_metrics(y["test"], raw["supervised"][0], 0.5)["pr_auc"]})
        for cname in ("C: All signals (simple fusion)", D):
            idx, mode = fusion_cfgs[cname]
            w = np.array(weights[cname]["weights"])
            z, usable, _ = fuse(Q[:, idx], M[:, idx], C[:, idx], w, mode, prior, eps)
            rob.append({"model": cname.split(":")[0] + (" (simple)" if mode == "simple" else " (confidence-aware)"),
                        "mask_rate": rate, "anomaly_coverage": float(M[:, 1].mean()),
                        "pr_auc": full_metrics(y["test"], np.where(usable, z, prior), 0.5)["pr_auc"]})
    rob = pd.DataFrame(rob)
    rob.to_csv(out / "robustness.csv", index=False)

    # --------------------------------------------------------------- latency
    log(f"{name}: latency")
    n_lat = min(cfg["evaluation"]["latency_samples"], len(parts["test"]))
    pick = rng.choice(len(parts["test"]), n_lat, replace=False)
    wD = np.array(weights[D]["weights"])
    for i in pick[:5]:  # warm-up
        bank.matrices(X["test"].iloc[[i]], parts["test"].iloc[[i]])
    lat = []
    for i in pick:
        t0 = time.perf_counter()
        Q, M, C, _ = bank.matrices(X["test"].iloc[[i]], parts["test"].iloc[[i]])
        z, usable, V = fuse(Q, M, C, wD, "confidence", prior, eps)
        pol.route(z, usable, V)
        lat.append((time.perf_counter() - t0) * 1000)
    latency = {"median_ms": float(np.median(lat)), "p95_ms": float(np.percentile(lat, 95)),
               "samples": int(n_lat), "batch_size": 1,
               "scope": "agents + calibration + fusion + routing; point-in-time features precomputed"}
    manifest["latency"] = latency
    main.loc[main["model"] == D, "latency_median_ms"] = latency["median_ms"]
    main.loc[main["model"] == D, "latency_p95_ms"] = latency["p95_ms"]
    main.to_csv(out / "main_results.csv", index=False)

    # ------------------------------------------------------- explanations
    log(f"{name}: explanations and case summaries")
    versions = {"supervised": "xgboost" if HAS_XGB else "hist_gb_fallback",
                "policy": pol.as_dict(), "seed": seed}
    rev_idx = np.flatnonzero(review)[: cfg["evaluation"]["explain_max_cases"]]
    contrib = sup.contributions(X["test"].iloc[rev_idx]) if len(rev_idx) else None
    zD, uD, VD = fused[D]["test"]
    Qt, Mt, _, _ = mats["test"]
    agent_out = {a: {"q": Qt[rev_idx, j], "m": Mt[rev_idx, j]} for j, a in enumerate(AGENTS)}
    recs = evidence_records(parts["test"].iloc[rev_idx], contrib, pre.features, agent_out,
                            {"z": zD[rev_idx], "V": VD[rev_idx], "category": cat[rev_idx]}, versions)
    with open(out / "evidence_records.jsonl", "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    sample = rng.choice(len(X["test"]), min(2000, len(X["test"])), replace=False)
    gcontrib = sup.contributions(X["test"].iloc[sample])
    if gcontrib is not None:
        imp = global_importance(gcontrib, pre.features)
        imp.to_csv(out / "global_importance.csv", index=False)
        plots.importance(imp, fig / "Figure_10_Global_Feature_Importance.png",
                         "Global attribution (supervised agent)")

    llm_cfg = cfg.get("llm_summary", {})
    summ = []
    for r in recs[: llm_cfg.get("max_cases", 100)]:
        mode, text = "template", template_summary(r)
        if llm_cfg.get("enabled") and llm_cfg.get("model"):
            try:
                text, mode = llm_summary(r, llm_cfg["model"]), "llm"
            except Exception as ex:  # keep structured evidence on any failure
                text, mode = f"[LLM failed: {ex}] " + text, "template_fallback"
        check = validate_summary(text, r, pre.features)
        summ.append({"case_id": r["case_id"], "mode": mode, "summary": text, **check})
    with open(out / "summaries.jsonl", "w") as f:
        for s in summ:
            f.write(json.dumps(s) + "\n")
    manifest["summary_validation"] = {
        "cases": len(summ), "valid_rate": float(np.mean([s["valid"] for s in summ])) if summ else None,
        "modes": pd.Series([s["mode"] for s in summ]).value_counts().to_dict() if summ else {}}

    # ---------------------------------------------------------------- figures
    log(f"{name}: figures")
    title = {"ieee_cis": "IEEE-CIS", "paysim": "PaySim",
             "paysim_no_balance": "PaySim (no balance features)"}.get(name, name)
    plots.performance_bars(main[main["model"].isin(
        ["Logistic Regression", "Random Forest", "XGBoost (A: supervised agent)",
         "C: All signals (simple fusion)", D])], fig / "Figure_4_Model_Performance_Comparison.png",
        f"{title}: test-set performance")
    curve_models = ["Logistic Regression", "Random Forest", "XGBoost (A: supervised agent)", D]
    curve_scores = {m.split(" (")[0] if m != D else "D: RAFA confidence-aware": scores[m]["test"]
                    for m in curve_models}
    plots.pr_curves(y["test"], curve_scores, fig / "Figure_5_Precision_Recall_Curve.png", title)
    plots.roc_curves(y["test"], curve_scores, fig / "Figure_6_ROC_Curve.png", title)
    plots.confusion(main[main["model"] == D].iloc[0].to_dict(), fig / "Figure_7_Confusion_Matrix.png",
                    f"{title}: D at validation threshold")
    plots.ablation(abl, fig / "Figure_8_Ablation_Study.png", f"{title}: ablation")
    plots.robustness(rob, fig / "Figure_9_Robustness_Analysis.png", f"{title}: missing inputs")

    timings["models_train_s"] = models_time
    manifest["timings"] = timings
    manifest["environment"] = {
        "python": sys.version.split()[0], "platform": platform.platform(),
        "processor": platform.processor(), "cpu_count": os.cpu_count(),
        "numpy": np.__version__, "pandas": pd.__version__, "sklearn": sklearn.__version__,
        "xgboost": __import__("xgboost").__version__ if HAS_XGB else "NOT INSTALLED (fallback)"}
    with open(out / "run_manifest.json", "w") as f:
        json.dump(manifest, f, indent=2, default=str)
    log(f"{name}: done -> {out}")
    return main


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--datasets", nargs="*")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    if not HAS_XGB:
        log("WARNING: xgboost not installed; using a sklearn fallback. Do not report these results.")
    names = args.datasets or [k for k, v in cfg["datasets"].items() if v.get("enabled")]
    for n in names:
        res = run_dataset(n, cfg["datasets"][n], cfg)
        cols = ["model", "pr_auc", "roc_auc", "precision", "recall", "f1", "fpr"]
        print(res[cols].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
