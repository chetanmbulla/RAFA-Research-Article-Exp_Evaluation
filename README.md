# RAFA experiments

Experiment pipeline for the Responsible Agentic Fraud Analysis (RAFA) paper. It trains the baselines and agents, runs confidence-aware risk aggregation and policy routing, and writes every table, figure and setting the paper needs. All numbers in the manuscript should be copied from the files this produces.

## 1. Get the data

- **IEEE-CIS Fraud Detection** (Kaggle competition `ieee-fraud-detection`): accept the competition rules, download `train_transaction.csv` and `train_identity.csv` into `data/ieee-cis/`.
- **PaySim** (Kaggle dataset `ealaxi/paysim1`): download `PS_20174392719_1491204439457_log.csv` into `data/paysim/`.

Record the download date and the licence/terms for the paper. The pipeline stores SHA-256 hashes of the files it reads.

## 2. Run (Google Colab or local)

```bash
pip install -r requirements.txt
python run_experiments.py --config config.yaml                 # both datasets
python run_experiments.py --config config.yaml --datasets paysim
```

In Colab, use a High-RAM runtime if available. IEEE-CIS needs roughly 6 to 10 GB of RAM. The Random Forest baseline is the slowest step; lower `models.random_forest.n_estimators` if needed and report the value used. For quick iteration set `dev_prefix_frac: 0.2`, but set it back to `null` for the final runs.

### Google Colab

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/chetanmbulla/RAFA-Research-Article-Exp_Evaluation/blob/main/colab_run.ipynb)

1. Click the badge (or File → Open notebook → GitHub → this repository → `colab_run.ipynb`).
2. Runtime → Change runtime type → High-RAM if available (no GPU needed).
3. Get the data in one of two ways:
   - **Drive:** upload `train_transaction.csv`, `train_identity.csv` and the PaySim CSV to `My Drive/rafa-data` (adjust file names in the settings cell), or
   - **Kaggle:** set `DATA_SOURCE = 'kaggle'` and add Colab secrets `KAGGLE_USERNAME` and `KAGGLE_KEY`; accept the IEEE-CIS competition rules on Kaggle first.
4. Runtime → Run all. Each dataset runs in its own process with a live log; results, logs, the config used and the code commit go to `My Drive/rafa-results/<timestamp>/`. To resume after a disconnect, set `RUN_NAME` to that folder name and run again; finished datasets are skipped.

Check the pipeline without real data (uses tiny synthetic files; never report these numbers):

```bash
python tests/make_synthetic.py
python run_experiments.py --config tests/smoke_config.yaml
```

## 3. What it does

| Step | RAFA component | Detail |
|---|---|---|
| Validation | Data Quality and Context Agent | Required fields, invalid rows to an exception queue (counted) |
| Context features | Data Quality and Context Agent | Point-in-time entity and counterparty history: prior count, time since previous, trailing-window counts, amount z-score and ratio vs prior mean |
| Split | Protocol | Chronological train / val_a / val_b / test (70/7.5/7.5/15) |
| Supervised score | Supervised Fraud Scoring Agent | XGBoost, early stopping on val_a |
| Anomaly score | Behavioural Anomaly Detection Agent | Isolation Forest on legitimate training rows; coverage flag when ≥50% of inputs present |
| Rule signal | Approved risk rules | Thresholds fixed from training quantiles (saved in the manifest) |
| Calibration | Risk Aggregation Agent | Isotonic per agent on val_a; reliability c_j per history region on val_a |
| Fusion | Risk Aggregation Agent | Simple vs confidence-aware fusion, weights chosen on val_b |
| Routing | Policy Coordinator | Low / Medium / High / Uncertain; High and Uncertain go to human review; no blocking |
| Explanation | Explainability Agent | Exact TreeSHAP contributions from XGBoost for reviewed cases |
| Summary | Generative Case-Summary Agent | Template by default; optional LLM; every summary checked against its evidence record |

Test data is used once, for final measurement. Thresholds, weights and calibrators are fitted on validation data only.

## 4. Outputs → paper

Per dataset in `results/<dataset>/`:

| File | Use in paper |
|---|---|
| `split_stats.csv` | Table 2 (dataset characteristics, prevalence per partition) |
| `run_manifest.json` | Table 3 (environment, versions, hyperparameters, seeds, split boundaries, fusion weights, thresholds, reliability, latency) |
| `main_results.csv` | Table 4 (PR-AUC, ROC-AUC, precision, recall, F1, FPR, Brier, ECE, 95% block-bootstrap CIs, training time, latency) |
| `ablation.csv` | Ablation table and Figure 8 |
| `robustness.csv` | Figure 9 (test-time feature masking) |
| `policy_routing.csv` | Risk-category distribution and fraud captured per category |
| `global_importance.csv` | Figure 10 (global attribution) |
| `evidence_records.jsonl`, `summaries.jsonl` | Explanation examples; summary validation rate |
| `figures/Figure_4..10_*.png` | Figures G1–G6 (300 dpi) |

Configurations: **A** XGBoost supervised agent alone; **B** supervised + anomaly, simple fusion; **C** all signals, simple fusion; **D** all signals, confidence-aware fusion; **E** D plus policy routing (metrics computed on the review queue, so PR-AUC/ROC-AUC do not apply).

## 5. Reporting notes

- PR-AUC is average precision (`sklearn.average_precision_score`).
- Binary metrics use the F1-maximising threshold chosen on val_b, except "Rule signal alone", which alerts when at least one rule fires.
- The Policy Coordinator's disagreement threshold is the `disagreement_quantile` of agent disagreement among val_b cases below the High threshold; those cases are routed Uncertain (to review).
- Ranking metrics use raw scores; Brier and ECE use isotonic-calibrated probabilities (fitted on val_b).
- CIs resample 50 contiguous time blocks of the test period, not individual rows.
- Latency covers agents, calibration, fusion and routing for one transaction at a time on the run's hardware; point-in-time features are precomputed and not included.
- PaySim is synthetic. Report it as a robustness check, not as real-world evidence.
- `paysim_no_balance` is a leakage sensitivity check: the same PaySim data without the four balance columns and the two balance-error features (so the `account_drained` rule is off too). PaySim balances nearly reveal the label (main-run PR-AUC ≈ 1.0), so report both runs.
- The default case summaries are template-based, so their 100% validation rate says nothing about LLMs. To support contribution 3, enable `llm_summary` (needs `pip install anthropic`, an `ANTHROPIC_API_KEY` and a model name) and report the measured validation rate.
- Results are only valid with XGBoost installed; the sklearn fallback exists for smoke tests.
