# TrustFlow AI — Experiment Log & Reproducibility Guide

All metrics reported here are **measured directly from saved JSON artifacts** in `artifacts/`. No results are fabricated or extrapolated.

---

## 1. Dataset: UNSW-NB15 (`data/unsw_nb15/splits/`)

- **Raw Combined**: `257,673` rows (`82,332` + `175,341`), 45 columns (`id` and `attack_cat` dropped).
- **Deduplication & Subsampling**: `103,989` duplicate 42-feature rows removed (`153,684` unique), stratified subsample of **`40,000` rows** (`random_state=42`), split stratified 70/15/15:
  - Train: `28,000` (`15,604` Normal / `12,396` Attack)
  - Validation: `6,000` (`3,343` Normal / `2,657` Attack)
  - Test: `6,000` (`3,344` Normal / `2,656` Attack)
- **TRAIN-Selected 12 Features**: `sttl`, `ct_state_ttl`, `tcprtt`, `dttl`, `ct_srv_dst`, `ackdat`, `dload`, `ct_dst_src_ltm`, `synack`, `dinpkt`, `sbytes`, `rate`.
- **Source Artifact**: `artifacts/unsw_nb15/dataset_summary.json`

**Reproduce Splits & TRAIN Preprocessing**:
```powershell
.\venv\Scripts\python.exe scripts\prepare_unsw_nb15.py
```

---

## 2. ML Experiments (UNSW-NB15 Reduced 12 Features)

All 6 models were trained on identical splits (`train=28,000`, `val=6,000`, `test=6,000`), tuned strictly on **Validation F1**, and evaluated **once on Test**.

**Source Artifact**: `artifacts/unsw_nb15/experiments.json`

| Model | Balanced | Tuned Params (Val) | Val F1 | Test Acc | Test Prec | Test Recall | Test F1 | Test ROC-AUC | Test PR-AUC | Confusion Matrix `[[TN, FP], [FN, TP]]` |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| Logistic Regression | No | `C=1.0` | 0.7422 | 0.7668 | 0.7100 | 0.8001 | 0.7523 | 0.8573 | 0.7703 | `[[2476, 868], [531, 2125]]` |
| Logistic Regression | Yes | `C=0.01` | 0.7829 | 0.7913 | 0.7084 | 0.8983 | 0.7922 | 0.8518 | 0.7552 | `[[2362, 982], [270, 2386]]` |
| Random Forest | No | `depth=20, min_leaf=1` | 0.8829 | 0.8970 | 0.8839 | 0.8833 | 0.8836 | 0.9715 | 0.9641 | `[[3036, 308], [310, 2346]]` |
| Random Forest | Yes | `depth=None, min_leaf=1` | 0.8822 | 0.8973 | 0.8720 | 0.9002 | 0.8859 | 0.9712 | 0.9637 | `[[2993, 351], [265, 2391]]` |
| **XGBoost** *(selected)* | **No** | `depth=6, lr=0.1` | **0.8909** | **0.8992** | **0.8916** | 0.8791 | 0.8853 | 0.9735 | **0.9680** | `[[3060, 284], [321, 2335]]` |
| XGBoost | Yes | `depth=6, lr=0.1, spw=1.2588` | 0.8887 | 0.8990 | 0.8763 | 0.8987 | **0.8874** | **0.9736** | 0.9679 | `[[3007, 337], [269, 2387]]` |

### Feature Ablation (Test Set)

| Configuration | Raw Features | Val F1 | Test Acc | Test F1 | Test ROC-AUC | Test PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Full Feature Set (`xgb_unbalanced`) | 42 | 0.8981 | 0.9065 | 0.8926 | 0.9776 | 0.9728 |
| Reduced Top-12 (`xgb_unbalanced`) | 12 | 0.8909 | 0.8992 | 0.8853 | 0.9735 | 0.9680 |
| Reduced minus TTL group (`-sttl, -dttl, -ct_state_ttl`, `xgb_balanced`) | 9 | 0.8880 | 0.8967 | 0.8845 | 0.9717 | 0.9654 |
| Reduced minus TCP-RTT group (`-tcprtt, -synack, -ackdat`, `xgb_unbalanced`) | 9 | 0.8899 | 0.9003 | 0.8861 | 0.9747 | 0.9683 |

---

## 3. Probability Calibration (Validation-Only Fit)

Fitted on `val` (`6,000` rows) for `xgb_unbalanced` and evaluated once on `test` (`6,000` rows). Selection rule: **minimum validation Brier score** (tie-break: validation ECE, 10 uniform bins).

**Source Artifact**: `artifacts/unsw_nb15/calibration_results.json`

| Method | Val Brier | Val ECE | Test Brier | Test ECE |
| :--- | :---: | :---: | :---: | :---: |
| Raw probabilities | 0.0673 | 0.0109 | 0.0658 | 0.0150 |
| Platt scaling (Logistic on logits) | 0.0672 | 0.0128 | 0.0658 | 0.0143 |
| **Isotonic regression** *(chosen)* | **0.0659** | **0.0001** | **0.0657** | **0.0125** |

---

## 4. Confidence Routing Evaluation & 12-Feature Overlap Check

Grid sweep over `low_threshold` (`0.05..0.40`) and `high_threshold` (`0.55..0.95`) on **calibrated validation probabilities**.
- **Selection Rule**: Maximize `automation_rate` subject to `automated_error_rate <= 2.0%`; if no pair satisfies the cap, fall back to `(low=0.0, high=1.0)` (100% `HUMAN_REVIEW`).
- **Selected Operating Point**: `low_threshold = 0.20`, `high_threshold = 0.75`.

**Source Artifact**: `artifacts/unsw_nb15/routing_eval.json`

| Split Subset | N | Acc | F1 | ROC-AUC | PR-AUC | Automation Rate | Human Review Rate | Automated Error Rate | False Clears / Escalates |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Validation (All)** | 6,000 | 0.9030 | 0.8909 | 0.9719 | 0.9643 | 75.28% | 24.72% | 1.99% | `19` (`0.77%`) / `71` (`3.48%`) |
| **Val (No train 12-feat dup)** | 5,591 | 0.9013 | 0.8849 | 0.9705 | 0.9598 | 74.98% | 25.02% | 2.12% | `18` (`0.75%`) / `71` (`3.94%`) |
| **Test (All, 1x final)** | 6,000 | 0.8992 | 0.8853 | 0.9735 | 0.9680 | **75.90%** | **24.10%** | **1.69%** | `17` (`0.68%`) / `60` (`2.95%`) |
| **Test (No train 12-feat dup)** | 5,587 | 0.8989 | 0.8811 | 0.9730 | 0.9651 | 76.02% | 23.98% | 1.81% | `17` (`0.70%`) / `60` (`3.31%`) |

*(Note: `409` validation rows and `413` test rows share an identical 12-feature vector with a row in `train.csv` because deduplication ran on all 42 raw features.)*

**Reproduce ML, Calibration & Routing Experiments**:
```powershell
.\venv\Scripts\python.exe scripts\run_experiments.py
```

---

## 5. RAG Retrieval & Grounding Evaluation (`artifacts/rag_eval.json`)

- **Index**: `2,000` stratified rows from `data/unsw_nb15/splits/train.csv`.
- **Queries**: `500` stratified rows from `data/unsw_nb15/splits/val.csv`, excluding `10` queries whose 12-feature vector matched the index → **`490` zero-overlap validation queries**.
- **Random-Retrieval Baseline**: Analytical `P@k = 0.5070`.
- **LLM Grounding Sample**: `10` stratified queries per config (`30` live Groq calls with `reasoning_effort="low"` and `max_tokens=2000`), with grounding scored strictly over `status == "available"` responses.

| Config | Top-k | Queries | Precision@k | Mean Cosine Similarity | LLM Available | Grounded (`passed / available`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `R0_no_retrieval` | 0 | 490 | — | — | 10 / 10 (100%) | 10 / 10 (**100%**) |
| `R1_top3` | 3 | 490 | **0.7952** | 0.9961 | 10 / 10 (100%) | 9 / 10 (**90%**) |
| `R2_top5` | 5 | 490 | **0.7943** | 0.9959 | 10 / 10 (100%) | 9 / 10 (**90%**) |

**Reproduce RAG Evaluation**:
```powershell
.\venv\Scripts\python.exe scripts\evaluate_rag.py
```
