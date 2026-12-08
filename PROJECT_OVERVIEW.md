# TrustFlow AI — Complete Technical & Architectural Guide

## 1. What Is TrustFlow AI?

**TrustFlow AI** is an **explainable, human-in-the-loop (HITL) cybersecurity event triage platform**.

Instead of trusting a binary ML classifier blindly on every alert—which either misses real intrusions (false negatives) or floods SOC analysts with false positives—TrustFlow AI uses **calibrated confidence-based three-way routing** paired with **evidence-grounded Retrieval-Augmented Generation (RAG)**:

1. **`AUTO_CLEAR` (`calibrated_prob < low_threshold`)**: High-confidence normal traffic is cleared automatically.
2. **`AUTO_ESCALATE` (`calibrated_prob > high_threshold`)**: High-confidence attacks are escalated automatically.
3. **`HUMAN_REVIEW` (`low_threshold <= calibrated_prob <= high_threshold`)**: Uncertain events are routed to a **Human Review Queue**, where an analyst inspects the features, retrieved historical evidence, and LLM explanation before deciding **`Attack`** or **`Normal`**.

Every single-event analysis is resilient to LLM outages: if no LLM key is configured or the LLM call fails, prediction, calibration, routing, and persistence still succeed and the UI displays an explicit **"Explanation unavailable"** state.

---

## 2. System Architecture & End-to-End Flow

```mermaid
flowchart TD
    A["React + Vite Frontend<br/>(Single Event / CSV Batch / Review / Eval / Settings)"] --> B["FastAPI Gateway (main.py)<br/>JWT Auth + Pydantic Validation"]
    B --> C["Shared Preprocessing (trustflow/preprocessing.py)<br/>Schema: UNSW-NB15 (12-feat) or Demo (12-feat)"]
    C --> D["Trained ML Classifier<br/>(UNSW XGBoost / Demo XGBoost)"]
    D --> E["Validation-Fit Calibrator (trustflow/routing.py)<br/>Isotonic Regression"]
    E --> F{"Confidence Routing<br/>(MongoDB settings or artifact defaults)"}
    F -- "prob < low_threshold" --> G["AUTO_CLEAR (Normal)"]
    F -- "prob > high_threshold" --> H["AUTO_ESCALATE (Attack)"]
    F -- "In between" --> I["HUMAN_REVIEW (Uncertain)"]
    B --> J["Precomputed RAG Matrix (trustflow/rag.py)<br/>all-MiniLM-L6-v2 NumPy Dot Product"]
    J --> K["Top-5 Historical Cases + Actual Feature Values"]
    K --> L["Grounded LLM Explanation<br/>(Groq / OpenAI / Anthropic + Unavailable Fallback)"]
    G & H & I & L --> M[("MongoDB (trustflow)<br/>users, cases, historical_cases, model_metrics, settings")]
    I --> N["Analyst Review Queue<br/>Confirm Attack / Mark Normal"]
    N --> O["Live Dashboard KPIs & Audit History"]
```

### Shared Inference Path (`_predict_batch_and_route` in `main.py`)
Single-event submissions (`/predict`, `/predict-unsw`) and CSV batch uploads (`/predict-csv`) execute the **exact same** validation, preprocessing, model inference, calibration, and routing code—preventing training/serving or single/batch skew.

---

## 3. Repository Structure

```text
TrustFlow AI/
├── main.py                                          # FastAPI backend (auth, prediction, CSV batch, RAG, artifacts, settings)
├── ml_pipeline.py                                   # Demo 2,000-row pipeline + Demo validation calibration
├── populate_db.py                                   # Encodes 2,000 demo cases with all-MiniLM-L6-v2 into MongoDB
├── requirements.txt                                 # Python dependencies
├── Dockerfile.backend                               # FastAPI backend container image
├── Dockerfile.frontend                              # Multi-stage Vite build + Nginx container image
├── docker-compose.yml                               # MongoDB 7 + Backend + Frontend orchestration
├── .env.example                                     # Environment variable template (no hardcoded secrets)
├── trustflow/                                       # Shared core Python package
│   ├── __init__.py
│   ├── preprocessing.py                             # Train-fitted Demo & UNSW-NB15 feature transforms
│   ├── schemas.py                                   # Pydantic schemas + row-by-row CSV validator
│   ├── routing.py                                   # 3-way confidence routing + Platt/Isotonic calibrator applier
│   └── rag.py                                       # Precomputed NumPy matrix RAG + grounded LLM + grounding checker
├── scripts/                                         # Reproducible offline experiment scripts
│   ├── prepare_unsw_nb15.py                         # Dedup, stratified 40k subsample/split, TRAIN-only feature selection
│   ├── run_experiments.py                           # Phase 2 (LR/RF/XGB + ablation), Phase 3 (Calibration), Phase 4 (Routing)
│   └── evaluate_rag.py                              # Phase 5 R0/R1/R2 retrieval & LLM grounding evaluation
├── data/unsw_nb15/
│   ├── README.md                                    # UNSW-NB15 schema, dedup, splits, and limitations
│   └── splits/                                      # train.csv (28,000), val.csv (6,000), test.csv (6,000)
├── artifacts/
│   ├── rag_eval.json                                # R0 vs R1 vs R2 P@k, similarity, availability & grounding results
│   └── unsw_nb15/
│       ├── dataset_summary.json                     # Exact raw/dedup/split counts & TRAIN feature rankings
│       ├── preprocessing_full.json                  # Full 42-feature TRAIN-fitted preprocessing stats
│       ├── preprocessing_reduced.json               # Top-12 TRAIN-selected preprocessing stats + schema bounds
│       ├── experiments.json                         # 6-model comparison, PR curves, and feature ablation results
│       ├── calibration_results.json                 # Raw vs Platt vs Isotonic Brier, ECE & reliability bins
│       ├── routing_eval.json                        # Validation threshold grid, Pareto frontier & 1x Test results
│       ├── best_reduced_model.joblib                # Selected UNSW-NB15 XGBoost model
│       └── calibrator.joblib                        # Selected validation-fit Isotonic calibrator
├── tests/
│   └── test_trustflow.py                            # 14 unit & integration tests (unittest/pytest)
├── docs/
│   └── EXPERIMENTS.md                               # Full measured tables & reproduction commands
├── .github/workflows/ci.yml                         # GitHub Actions CI (MongoDB service + backend tests + frontend lint/build)
└── frontend/
    ├── nginx.conf                                   # SPA routing for Dockerized Nginx
    ├── tailwind.config.js                           # #2C2A4A primary / #E5E3F8 secondary theme tokens
    └── src/
        ├── api.js                                   # Centralized Axios instance (VITE_API_URL + JWT interceptor)
        ├── App.jsx                                  # Responsive sidebar layout, 401 auto-logout, routes
        ├── Auth.jsx                                 # Sign In / Sign Up
        ├── Dashboard.jsx                            # 4 KPI cards + Recharts routing breakdown
        ├── SubmitCase.jsx                           # UNSW-NB15 & Demo single forms + CSV batch uploader
        ├── DecisionResult.jsx                       # Probability meter, top features, RAG evidence & explanation
        ├── ReviewQueue.jsx                          # Searchable pending queue + Confirm Attack / Mark Normal
        ├── CaseHistory.jsx                          # Filterable, paginated audit log + View / Delete
        ├── ModelEvaluation.jsx                      # Charts & tables loaded dynamically from /evaluation-artifacts
        └── Settings.jsx                             # Live threshold preview & GET/PUT /settings editor
```

---

## 4. Datasets & Preprocessing

TrustFlow AI maintains **two completely separate dataset schemas** (never mixing or faking mappings between them):

### A. Real Dataset: UNSW-NB15 (`data/unsw_nb15/`)
- **Raw Combined**: `train.csv` (`82,332`) + `test.csv` (`175,341`) = **`257,673` rows**, 45 columns (`id` and `attack_cat` dropped to prevent leakage).
- **Deduplication**: Removed `103,989` duplicate feature vectors (`153,684` unique rows).
- **Stratified Subsample & Splits (`random_state=42`)**: Subsampled `40,000` unique rows (`55.73%` Normal / `44.27%` Attack), split 70 / 15 / 15:
  - **Train**: `28,000` (`15,604` Normal / `12,396` Attack)
  - **Validation**: `6,000` (`3,343` Normal / `2,657` Attack)
  - **Test**: `6,000` (`3,344` Normal / `2,656` Attack)
- **TRAIN-Only Feature Selection**: Using a balanced Random Forest fit strictly on `train.csv`, the top 12 features were selected for the interactive UI & reduced CSV schema:
  `sttl`, `ct_state_ttl`, `tcprtt`, `dttl`, `ct_srv_dst`, `ackdat`, `dload`, `ct_dst_src_ltm`, `synack`, `dinpkt`, `sbytes`, `rate`.
- **TRAIN-Only Preprocessing (`trustflow/preprocessing.py`)**: Missing-value indicators, `TRAIN` median imputation, `TRAIN` `[0.5%, 99.5%]` percentile clipping, `TRAIN` top-K categorical encoding (`service == '-'` normalized to `'UNKNOWN'`), and `TRAIN` `StandardScaler` statistics (used for Logistic Regression).

### B. Synthetic Demo Dataset (`trustflow_cybersecurity_event_dataset_2000_full.csv`)
- **Size**: `2,000` rows (`1,400` Normal / `600` Attack, `30.0%` positive), 12 features (`network_bytes`, `connection_duration_sec`, `failed_login_count`, `unique_ports_contacted`, `outbound_connections`, `unusual_login_hour`, `payload_size_kb`, `reputation_score`, `previous_incidents`, `connection_frequency`, `protocol_type`, `is_foreign_location`), containing `390` `NaN` values.
- **Role**: Kept for the Demo schema form and as the 2,000-case `historical_cases` RAG corpus. Because it is small and noisy (Test F1 = `0.4125`, ROC-AUC = `0.6594`), UNSW-NB15 serves as the primary quantitative benchmark.

---

## 5. Measured Experimental Results

All numbers below come directly from saved JSON artifacts (`artifacts/unsw_nb15/*.json`, `artifacts/rag_eval.json`, and `metrics.json`). See [docs/EXPERIMENTS.md](file:///C:/Users/HP/OneDrive/Desktop/Tanishka/TrustFlow%20AI/docs/EXPERIMENTS.md) for full confusion matrices and commands.

### A. UNSW-NB15 Model Comparison (Reduced 12 Features, Single Test Evaluation)
Tuned on Train/Validation only; best model selected by Validation F1:

| Model | Balanced | Val F1 | Test Acc | Test Prec | Test Recall | Test F1 | Test ROC-AUC | Test PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | No | 0.7422 | 0.7668 | 0.7100 | 0.8001 | 0.7523 | 0.8573 | 0.7703 |
| Logistic Regression | Yes | 0.7829 | 0.7913 | 0.7084 | 0.8983 | 0.7922 | 0.8518 | 0.7552 |
| Random Forest | No | 0.8829 | 0.8970 | 0.8839 | 0.8833 | 0.8836 | 0.9715 | 0.9641 |
| Random Forest | Yes | 0.8822 | 0.8973 | 0.8720 | 0.9002 | 0.8859 | 0.9712 | 0.9637 |
| **XGBoost** *(selected)* | **No** | **0.8909** | **0.8992** | **0.8916** | 0.8791 | 0.8853 | 0.9735 | **0.9680** |
| XGBoost | Yes | 0.8887 | 0.8990 | 0.8763 | 0.8987 | **0.8874** | **0.9736** | 0.9679 |

- **Feature Ablation (Test)**: Full 42-feature XGBoost (`F1 = 0.8926`, `PR-AUC = 0.9728`) vs. Reduced 12 (`F1 = 0.8853`, `PR-AUC = 0.9680`) vs. minus TTL group (`F1 = 0.8845`, `PR-AUC = 0.9654`) vs. minus TCP-RTT group (`F1 = 0.8861`, `PR-AUC = 0.9683`).

### B. Probability Calibration (Fit on Validation Only)
| Method | Val Brier | Val ECE | Test Brier | Test ECE |
| :--- | :---: | :---: | :---: | :---: |
| Raw | 0.0673 | 0.0109 | 0.0658 | 0.0150 |
| Platt Scaling | 0.0672 | 0.0128 | 0.0658 | 0.0143 |
| **Isotonic Regression** *(chosen)* | **0.0659** | **0.0001** | **0.0657** | **0.0125** |

### C. Confidence Routing Evaluation (Calibrated Probabilities)
- **Rule**: Maximize validation `automation_rate` subject to `automated_error_rate <= 2.0%`.
- **Selected Thresholds**: `low_threshold = 0.20`, `high_threshold = 0.75`.
- **Validation (`6,000`)**: `75.28%` automated (`24.72%` human review), `1.99%` automated error (`19` false clears / `0.77%` of cleared, `71` false escalates / `3.48%` of escalated).
- **Test (`6,000`, evaluated once)**: **`75.90%` automated** (`24.10%` human review), **`1.69%` automated error** (`17` false clears / `0.68%` of cleared, `60` false escalates / `2.95%` of escalated).

### D. RAG Retrieval & Grounding Evaluation (`artifacts/rag_eval.json`)
Evaluated on an 80/20 stratified split (`1,600` index cases / `400` retrieval queries / `10` live Groq `openai/gpt-oss-20b` grounding samples per config):
- **`R0_no_retrieval`** (`k=0`): `100%` LLM available, `100%` grounding pass rate.
- **`R1_top3`** (`k=3`): `P@3 = 0.5842`, `mean_similarity = 0.9965`, `80%` LLM available, `100%` grounding pass rate.
- **`R2_top5`** (`k=5`): `P@5 = 0.5915`, `mean_similarity = 0.9963`, `90%` LLM available, `100%` grounding pass rate.

---

## 6. Backend API & MongoDB Schema

### FastAPI Endpoints (`main.py`)
All routes except `/signup` and `/login` require an `Authorization: Bearer <jwt>` header:

| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `POST` | `/signup`, `/login` | Account creation (`bcrypt`) & OAuth2 HS256 JWT login (24h expiry) |
| `GET` | `/schemas` | Returns `demo` and `unsw_nb15` schema definitions, availability, and examples |
| `POST` | `/predict` | Single-event inference (`demo` schema) + calibration + routing + RAG + LLM |
| `POST` | `/predict-unsw` | Single-event inference (`unsw_nb15` 12-feature schema) + calibration + routing + RAG + LLM |
| `POST` | `/predict-csv` | Multipart CSV batch validation (`dataset=demo|unsw_nb15`, `persist=bool`) + per-row predictions/errors + summary |
| `GET` | `/review-queue` | Pending `HUMAN_REVIEW` cases awaiting analyst classification |
| `POST` | `/human-decision` | Submits `"Attack"` or `"Normal"` for a `case_id` and sets UTC `reviewed_at` |
| `GET` | `/metrics` | Live counts, `automation_rate`, `human_review_rate`, and `ai_human_agreement_rate` |
| `GET` | `/evaluation-artifacts` | Serves saved offline experiment, calibration, routing, and RAG JSON artifacts |
| `GET` / `PUT` | `/settings` | Reads and validates/updates `0 <= low_threshold < high_threshold <= 1` in MongoDB |
| `GET` | `/case-history` | Paginated, filterable (`routing`, `decision`) audit log |
| `GET` / `DELETE` | `/case/{case_id}` | Fetches full case details or deletes a case |

### MongoDB Collections (`trustflow` Database)
- `users`: `username`, `hashed_password`
- `historical_cases`: `case_id`, `input_data` (NaN-sanitized), `attack_label`, `embedding` (384-d `all-MiniLM-L6-v2`), `human_decision`, `created_at`
- `cases`: `case_id`, `dataset`, `input_data`, `raw_probability`, `attack_probability`, `calibrator_used`, `low_threshold`, `high_threshold`, `model_used`, `routing_decision`, `predicted_label`, `top_contributing_features`, `similar_cases`, `evidence_relevance`, `explanation`, `explanation_status`, `human_decision`, `created_at`, `reviewed_at`
- `model_metrics`: saved Demo evaluation runs and feature importances
- `settings`: active `low_threshold` and `high_threshold`

---

## 7. Frontend UI (`frontend/src/`)

Redesigned with the **Primary `#2C2A4A`** / **Secondary `#E5E3F8`** palette and green (`AUTO_CLEAR`), amber (`HUMAN_REVIEW`), red (`AUTO_ESCALATE`) badges:
- **Dashboard (`/`)**: 4 KPI cards (Total Cases, Automation Rate, Human-Review Rate, AI-Human Agreement) + Recharts routing breakdown bar chart.
- **Submit & CSV (`/submit`)**: Schema switcher (`UNSW-NB15 Real` vs `Demo 12-Feature`), Single Event form, and Batch CSV upload with sample CSV download, summary cards, and per-row error/prediction table.
- **Decision Result (`/case/:id`)**: Calibrated threat probability bar with threshold zones, top contributing features, retrieved similar cases with feature values, and grounded explanation (with explicit `Explanation unavailable` fallback).
- **Review Queue (`/review`)**: Searchable queue of uncertain cases with feature grids, retrieved cases, and **Confirm Attack** / **Mark Normal** actions.
- **Case History (`/history`)**: Routing & decision filters, pagination, **View**, and **Delete**.
- **Model Evaluation (`/evaluation`)**: Live charts and tables from `/evaluation-artifacts` (Model Comparison table, Test PR Curve, Test Reliability Diagram, Validation Pareto Automation-vs-Error curve, Feature Ablation, and RAG Evaluation).
- **Settings (`/settings`)**: Live zone preview bar and validated `GET`/`PUT /settings` editor.

---

## 8. Verification, CI/CD & Containerization

- **Tests (`tests/test_trustflow.py`)**: 14 unit and integration tests covering CSV validation, all 3 routing decisions, preprocessing & calibration, NumPy RAG retrieval + grounding checker, LLM failure resilience, auth `401` checks, `422` validation, human review persistence, and `/evaluation-artifacts` (**14 / 14 passed** in `5.491s` against local MongoDB).
- **Frontend Checks**: `npm run lint` (`oxlint` — **0 warnings, 0 errors**) and `npm run build` (`vite build` — succeeded).
- **CI (`.github/workflows/ci.yml`)**: Runs `pytest` against a `mongo:7` service container plus frontend `oxlint` and `vite build` on every push and PR.
- **Docker (`docker-compose.yml`)**: Orchestrates `mongo:7`, `backend` (`Dockerfile.backend`), and `frontend` (`Dockerfile.frontend`) with secrets passed solely via environment variables (see `.env.example`). *(Note: Docker files are authored and reviewed statically; `docker compose up` has not yet been executed against a local Docker daemon.)*
