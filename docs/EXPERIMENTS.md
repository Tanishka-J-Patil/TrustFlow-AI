# TrustFlow AI — Experiment Log & Reproducibility Guide

All metrics reported here are **measured directly from saved JSON artifacts** in `artifacts/`. No results are fabricated or extrapolated.

---

## 1. Dataset: UNSW-NB15 (`data/unsw_nb15/splits/`)

- **Raw Combined**: `257,673` rows (`82,332` + `175,341`), 45 columns (`id` and `attack_cat` dropped).
- **12-Feature Conflict Handling & Deduplication**:
  - Grouping raw rows by the 12 model features (`UNSW_REDUCED_COLS`) produced `140,180` unique 12-feature groups.
  - **`634` groups (`5,931` rows)** had conflicting labels (`0` and `1`): `189` exact 50/50 ties and `445` majority-skewed conflicting groups. All `634` conflicting groups were dropped so no ambiguous 12-feature vectors appear across splits.
  - Deduplicating the remaining rows on the 12 features removed `112,196` non-conflicting duplicates, leaving **`139,546` clean unique 12-feature rows**.
- **Stratified Subsample & Splits (`random_state=42`)**: Subsampled **`40,000` rows**, split stratified 70/15/15 with **zero 12-feature overlap**:
  - Train: `28,000` (`16,112` Normal / `11,888` Attack)
  - Validation: `6,000` (`3,452` Normal / `2,548` Attack)
  - Test: `6,000` (`3,453` Normal / `2,547` Attack)
- **12 Model Features**: `sttl`, `ct_state_ttl`, `tcprtt`, `dttl`, `ct_srv_dst`, `ackdat`, `dload`, `ct_dst_src_ltm`, `synack`, `dinpkt`, `sbytes`, `rate`.
- **Source Artifact**: `artifacts/unsw_nb15/dataset_summary.json`

**Reproduce Splits & TRAIN Preprocessing**:
```powershell
.\venv\Scripts\python.exe scripts\prepare_unsw_nb15.py
```

---

## 2. ML Experiments (UNSW-NB15 Reduced 12 Features)

All 6 models were trained on identical zero-overlap splits (`train=28,000`, `val=6,000`, `test=6,000`), tuned strictly on **Validation F1**, and evaluated **once on Test**.

**Source Artifact**: `artifacts/unsw_nb15/experiments.json`

| Model | Balanced | Tuned Params (Val) | Val F1 | Test Acc | Test Prec | Test Recall | Test F1 | Test ROC-AUC | Test PR-AUC | Confusion Matrix `[[TN, FP], [FN, TP]]` |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| Logistic Regression | No | `C=0.01` | 0.7967 | 0.8118 | 0.7272 | 0.8909 | 0.8008 | 0.8923 | 0.8171 | `[[2602, 851], [278, 2269]]` |
| Logistic Regression | Yes | `C=1.0` | 0.8093 | 0.8170 | 0.7207 | 0.9289 | 0.8117 | 0.8933 | 0.8154 | `[[2536, 917], [181, 2366]]` |
| Random Forest | No | `depth=20, min_leaf=1` | 0.8893 | 0.9050 | 0.8777 | 0.9018 | 0.8896 | 0.9739 | 0.9640 | `[[3133, 320], [250, 2297]]` |
| Random Forest | Yes | `depth=None, min_leaf=3` | 0.8865 | 0.8982 | 0.8457 | 0.9297 | 0.8857 | 0.9734 | 0.9641 | `[[3021, 432], [179, 2368]]` |
| **XGBoost** *(selected)* | **No** | `depth=6, lr=0.1` | **0.8902** | **0.9118** | **0.8926** | 0.9007 | **0.8966** | **0.9765** | **0.9689** | `[[3177, 276], [253, 2294]]` |
| XGBoost | Yes | `depth=6, lr=0.1, spw=1.3553` | 0.8894 | 0.9063 | 0.8683 | 0.9187 | 0.8928 | 0.9761 | 0.9680 | `[[3098, 355], [207, 2340]]` |

### Feature Ablation (Test Set)

| Configuration | Raw Features | Val F1 | Test Acc | Test F1 | Test ROC-AUC | Test PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Full Feature Set (`xgb_balanced`) | 42 | 0.9008 | 0.9090 | 0.8955 | 0.9780 | 0.9718 |
| Reduced Top-12 (`xgb_unbalanced`) | 12 | 0.8902 | 0.9118 | 0.8966 | 0.9765 | 0.9689 |
| Reduced minus TTL group (`-sttl, -dttl, -ct_state_ttl`, `xgb_unbalanced`) | 9 | 0.8876 | 0.9047 | 0.8882 | 0.9738 | 0.9648 |
| Reduced minus TCP-RTT group (`-tcprtt, -synack, -ackdat`, `xgb_unbalanced`) | 9 | 0.8946 | 0.9137 | 0.8983 | 0.9764 | 0.9684 |

---

## 3. Probability Calibration (Validation-Only Fit)

Fitted on `val` (`6,000` rows) for `xgb_unbalanced` and evaluated once on `test` (`6,000` rows). Selection rule: **minimum validation Brier score** (tie-break: validation ECE, 10 uniform bins).

**Source Artifact**: `artifacts/unsw_nb15/calibration_results.json`

| Method | Val Brier | Val ECE | Test Brier | Test ECE |
| :--- | :---: | :---: | :---: | :---: |
| Raw probabilities | 0.0625 | 0.0116 | 0.0611 | 0.0100 |
| Platt scaling (Logistic on logits) | 0.0625 | 0.0108 | 0.0610 | 0.0096 |
| **Isotonic regression** *(chosen)* | **0.0613** | **0.0000** | **0.0611** | **0.0095** |

---

## 4. Confidence Routing Evaluation

Grid sweep over `low_threshold` (`0.05..0.40`) and `high_threshold` (`0.55..0.95`) on **calibrated validation probabilities**.
- **Selection Rule**: Maximize `automation_rate` subject to `automated_error_rate <= 2.0%`; if no pair satisfies the cap, fall back to `(low=0.0, high=1.0)` (100% `HUMAN_REVIEW`).
- **Selected Operating Point**: `low_threshold = 0.20`, `high_threshold = 0.70`.
- **12-Feature Overlap Verified**: `0` duplicate 12-feature rows in Validation (`6,000/6,000` unique) and `0` in Test (`6,000/6,000` unique).

**Source Artifact**: `artifacts/unsw_nb15/routing_eval.json`

| Split | N | Automation Rate | Human Review Rate | Automated Error Rate | False Clears (count / % of cleared) | False Escalates (count / % of escalated) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Validation** | 6,000 | 78.32% (`4,699`) | 21.68% (`1,301`) | 1.94% (`91/4,699`) | 21 (`0.78%`) | 70 (`3.48%`) |
| **Test (1x final)** | 6,000 | **78.18%** (`4,691`) | **21.82%** (`1,309`) | **2.07%** (`97/4,691`) | 32 (`1.20%`) | 65 (`3.21%`) |

*(Honest note: The `<= 2.0%` error cap was met on validation at `1.94%`; on the unseen test split it measured `2.07%`, `0.07` percentage points above the validation target.)*

**Reproduce ML, Calibration & Routing Experiments**:
```powershell
.\venv\Scripts\python.exe scripts\run_experiments.py
```

---

## 5. RAG Retrieval & Grounding Evaluation (`artifacts/rag_eval.json`)

- **Index**: `2,000` stratified rows from `data/unsw_nb15/splits/train.csv`.
- **Queries**: `500` stratified rows from `data/unsw_nb15/splits/val.csv` (`0` overlapping 12-feature queries excluded).
- **Random-Retrieval Baseline**: Analytical `P@k = 0.5115`.
- **LLM Grounding Sample**: `10` stratified queries per config (`30` live Groq calls with `reasoning_effort="low"` and `max_tokens=2000`), with grounding scored strictly over `status == "available"` responses.

| Config | Top-k | Queries | Precision@k | Mean Cosine Similarity | LLM Available | Grounded (`passed / available`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `R0_no_retrieval` | 0 | 500 | — | — | 10 / 10 (100%) | 10 / 10 (**100%**) |
| `R1_top3` | 3 | 500 | **0.8000** | 0.9959 | 10 / 10 (100%) | 10 / 10 (**100%**) |
| `R2_top5` | 5 | 500 | **0.7916** | 0.9957 | 10 / 10 (100%) | 10 / 10 (**100%**) |

**Reproduce RAG Evaluation**:
```powershell
.\venv\Scripts\python.exe scripts\evaluate_rag.py
```
