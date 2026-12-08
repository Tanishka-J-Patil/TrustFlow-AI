# TrustFlow AI — Experiment Log & Reproducibility Guide

All metrics reported here are **measured directly from saved JSON artifacts** in `artifacts/` and `metrics.json`. No results are fabricated or extrapolated.

---

## 1. Datasets

### A. Demo Synthetic Dataset (`trustflow_cybersecurity_event_dataset_2000_full.csv`)
- **Rows / Features**: 2,000 rows (`1,400` Normal / `600` Attack, 30.0% positive), 12 features (`network_bytes`, `connection_duration_sec`, `failed_login_count`, `unique_ports_contacted`, `outbound_connections`, `unusual_login_hour`, `payload_size_kb`, `reputation_score`, `previous_incidents`, `connection_frequency`, `protocol_type`, `is_foreign_location`).
- **Missing Values**: 390 missing entries (`reputation_score`: 90, `payload_size_kb`: 80, `connection_duration_sec`: 70, `connection_frequency`: 60, `network_bytes`: 50, `failed_login_count`: 40).
- **Limitations**: Small, likely synthetic benchmark with weak signal separability (best test F1 = `0.4125`, ROC-AUC = `0.6594`; validation calibration Brier = `0.1957`). Kept for the Demo schema form and RAG historical corpus; not representative of real network intrusion traffic.

### B. Real UNSW-NB15 Dataset (`data/unsw_nb15/splits/`)
- **Raw Combined**: 257,673 rows (`82,332` + `175,341`), 45 columns (`id` and `attack_cat` dropped).
- **Deduplication & Subsampling**: 103,989 duplicate feature rows removed (`153,684` unique), stratified subsample of **40,000 rows** (`random_state=42`), split stratified 70/15/15:
  - Train: `28,000` (`15,604` Normal / `12,396` Attack)
  - Validation: `6,000` (`3,343` Normal / `2,657` Attack)
  - Test: `6,000` (`3,344` Normal / `2,656` Attack)
- **Source Artifact**: `artifacts/unsw_nb15/dataset_summary.json`

**Reproduce Phase 1 Splits & Preprocessing**:
```powershell
.\venv\Scripts\python.exe scripts\prepare_unsw_nb15.py
```

---

## 2. ML Experiments (Phase 2 — UNSW-NB15 Reduced 12 Features)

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

### Notable Negative / Diagnostic Findings
- Balancing Logistic Regression improved Test F1 (`0.7523` → `0.7922`) via higher recall, but **degraded** Test ROC-AUC (`0.8573` → `0.8518`) and Test PR-AUC (`0.7703` → `0.7552`).
- Linear models lag tree ensembles by ~0.09–0.13 F1 and ~0.20 PR-AUC due to non-linear interactions across TTL, load, and TCP timing features.

### Feature Ablation (Test Set)

| Configuration | Raw Features | Val F1 | Test Acc | Test F1 | Test ROC-AUC | Test PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Full Feature Set (`xgb_unbalanced`) | 42 | 0.8981 | 0.9065 | 0.8926 | 0.9776 | 0.9728 |
| Reduced Top-12 (`xgb_unbalanced`) | 12 | 0.8909 | 0.8992 | 0.8853 | 0.9735 | 0.9680 |
| Reduced minus TTL group (`-sttl, -dttl, -ct_state_ttl`, `xgb_balanced`) | 9 | 0.8880 | 0.8967 | 0.8845 | 0.9717 | 0.9654 |
| Reduced minus TCP-RTT group (`-tcprtt, -synack, -ackdat`, `xgb_unbalanced`) | 9 | 0.8899 | 0.9003 | 0.8861 | 0.9747 | 0.9683 |

*(Observation: Dropping the 3 redundant TCP handshake timing features slightly improved test PR-AUC `0.9680` → `0.9683` and F1 `0.8853` → `0.8861`, whereas dropping the TTL group degraded all metrics.)*

### Demo Pipeline Baseline (`metrics.json`, 2,000-row synthetic split: 1400/300/300)
- `XGBoost (Balanced)` *(selected)*: Acc `0.6867`, Prec `0.4714`, Rec `0.3667`, F1 `0.4125`, ROC-AUC `0.6594`
- `Random Forest (Balanced)`: Acc `0.6700`, Prec `0.4308`, Rec `0.3111`, F1 `0.3613`, ROC-AUC `0.6658`
- `XGBoost (Unbalanced)`: Acc `0.6867`, Prec `0.4565`, Rec `0.2333`, F1 `0.3088`, ROC-AUC `0.6548`
- `Random Forest (Unbalanced)`: Acc `0.6900`, Prec `0.4516`, Rec `0.1556`, F1 `0.2314`, ROC-AUC `0.6471`

**Reproduce Demo Pipeline**:
```powershell
.\venv\Scripts\python.exe ml_pipeline.py
```

---

## 3. Probability Calibration (Phase 3 — Validation-Only Fit)

Fitted on `val` (`6,000` rows) for the selected `xgb_unbalanced` UNSW-NB15 Reduced model and evaluated once on `test` (`6,000` rows). Selection rule: **minimum validation Brier score** (tie-break: validation ECE, 10 uniform bins).

**Source Artifact**: `artifacts/unsw_nb15/calibration_results.json`

| Method | Val Brier | Val ECE | Test Brier | Test ECE |
| :--- | :---: | :---: | :---: | :---: |
| Raw probabilities | 0.0673 | 0.0109 | 0.0658 | 0.0150 |
| Platt scaling (Logistic on logits) | 0.0672 | 0.0128 | 0.0658 | 0.0143 |
| **Isotonic regression** *(chosen)* | **0.0659** | **0.0001** | **0.0657** | **0.0125** |

---

## 4. Confidence Routing Evaluation (Phase 4)

Grid sweep over `low_threshold` (`0.05..0.40`) and `high_threshold` (`0.55..0.95`) on **calibrated validation probabilities**.
- **Selection Rule**: Maximize `automation_rate` subject to `automated_error_rate <= 2.0%`.
- **Selected Operating Point**: `low_threshold = 0.20`, `high_threshold = 0.75`.

**Source Artifact**: `artifacts/unsw_nb15/routing_eval.json`

| Split | Automation Rate | Human Review Rate | Automated Error Rate | False Clears (count / % of cleared) | False Escalates (count / % of escalated) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Validation** (`N=6,000`) | 75.28% (`4,517`) | 24.72% (`1,483`) | 1.99% (`90/4,517`) | 19 (`0.77%`) | 71 (`3.48%`) |
| **Test (1x final)** (`N=6,000`) | **75.90%** (`4,554`) | **24.10%** (`1,446`) | **1.69%** (`77/4,554`) | **17 (`0.68%`)** | **60 (`2.95%`)** |

**Reproduce Phases 2–4**:
```powershell
.\venv\Scripts\python.exe scripts\run_experiments.py
```

---

## 5. RAG Evaluation (Phase 5)

Evaluated on an 80/20 stratified split of the 2,000-row `historical_cases` corpus (`1,600` index vectors, `400` held-out retrieval queries, `10` stratified queries per config for live Groq `openai/gpt-oss-20b` grounding checks).

**Source Artifact**: `artifacts/rag_eval.json`

| Config | Top-k | Retrieval Queries | Precision@k | Mean Cosine Similarity | LLM Queries | LLM Available Rate | Grounding Pass Rate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `R0_no_retrieval` | 0 | 400 | — | — | 10 | 100% | 100% |
| `R1_top3` | 3 | 400 | 0.5842 | 0.9965 | 10 | 80% | 100% |
| `R2_top5` | 5 | 400 | 0.5915 | 0.9963 | 10 | 90% | 100% |

### Honest Findings from RAG Evaluation
- **Embedding saturation**: Generic sentence embeddings (`all-MiniLM-L6-v2`) on `"key: value, ..."` tabular strings cluster near `0.996` cosine similarity across pairs, yielding modest neighbor label agreement (`precision@5 = 0.5915`).
- **LLM availability**: Groq `openai/gpt-oss-20b` occasionally returned empty output within the token cap (`80%` available in R1, `90%` in R2); the resilient fallback (`explanation_status="unavailable"`) preserved prediction and routing without failing requests.
- **Grounding**: Across all 30 sampled queries, `100%` passed the rule-based check (no fabricated case IDs, similarity scores, or ungrounded evidence labels).

**Reproduce Phase 5**:
```powershell
.\venv\Scripts\python.exe scripts\evaluate_rag.py
```

---

## 6. Measured vs. Not Yet Measured

- **Measured**: All dataset split counts, 6-model comparisons, feature ablations, Platt/Isotonic calibration metrics, routing trade-off sweep and single Test evaluation, RAG `P@k` / similarity / grounding checks, 14 unit & integration tests (`tests/test_trustflow.py`), and `oxlint` + `vite build`.
- **Not Yet Measured**: `docker compose up` runtime build/startup inside a Docker daemon (Docker build/compose files are authored and reviewed, not executed locally here); live human SOC analyst turnaround time or production traffic throughput.
