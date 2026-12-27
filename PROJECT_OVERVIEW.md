# TrustFlow AI — Complete Technical & Architectural Guide

## 1. What Is TrustFlow AI?

**TrustFlow AI** is an **explainable, human-in-the-loop (HITL) cybersecurity event triage platform** built exclusively around the **UNSW-NB15** network intrusion dataset.

Instead of forcing an automated binary **Attack / Normal** action on every alert, TrustFlow AI uses **Isotonic-calibrated confidence routing** backed by **train-only semantic Retrieval-Augmented Generation (RAG)** and **live explanation grounding checks**:

1. **`AUTO_CLEAR` (`calibrated_prob < low_threshold`)**: High-confidence normal flows are cleared automatically.
2. **`AUTO_ESCALATE` (`calibrated_prob > high_threshold`)**: High-confidence attack flows are escalated automatically.
3. **`HUMAN_REVIEW` (`low_threshold <= calibrated_prob <= high_threshold`)**: Uncertain events are queued for analyst classification (`Attack` or `Normal`), with `reviewed_by` / `reviewed_at` recorded and repeat reviews blocked (`409 Conflict`).

---

## 2. End-to-End Architecture

```mermaid
flowchart TD
    A["React + Vite Frontend<br/>(Single Event / CSV Batch / Review / Eval / Settings)"] --> B["FastAPI Gateway (main.py)<br/>Required JWT_SECRET + RBAC (admin/analyst) + CSV Limits"]
    B --> C["Shared Preprocessing (trustflow/preprocessing.py)<br/>UNSW-NB15 12 TRAIN-Selected Features"]
    C --> D["XGBoost Classifier + Isotonic Calibrator<br/>(trustflow/routing.py)"]
    D --> E{"Confidence Routing<br/>(MongoDB settings or artifact fallback)"}
    E -- "prob < low_threshold" --> F["AUTO_CLEAR (Normal)"]
    E -- "prob > high_threshold" --> G["AUTO_ESCALATE (Attack)"]
    E -- "Between Thresholds" --> H["HUMAN_REVIEW (Uncertain)"]
    B --> I["Precomputed RAG Matrix (trustflow/rag.py)<br/>UNSW Train-Only all-MiniLM-L6-v2 Dot Product"]
    I --> J["Top-5 Train Cases + Actual Feature Values"]
    J --> K["LLM Explanation + Live Grounding Flagging<br/>(check_explanation_grounding + Unavailable Fallback)"]
    F & G & H & K --> L[("MongoDB (trustflow)<br/>users, cases, historical_cases, settings")]
    H --> M["Analyst Review Queue<br/>(Records reviewer & blocks repeat reviews)"]
```

- Single events (`POST /predict`), batch CSV uploads (`POST /predict-csv`), and on-demand batch explanations (`POST /case/{case_id}/explain`) share the same preprocessing, calibration, and routing code.
- CSV batch uploads persist valid rows by default (`persist=true`, `explanation_status="not_generated"`) within `MAX_CSV_BYTES` (2 MB) and `MAX_CSV_ROWS` (1,000 rows), allowing analysts to generate grounded RAG+LLM explanations on demand when opening a case.

---

## 3. Repository Structure

```text
TrustFlow AI/
├── main.py                                # FastAPI backend (JWT, RBAC, UNSW inference, CSV batch, on-demand explain, RAG, settings)
├── populate_db.py                         # Precomputes UNSW train-only RAG seed cache (.npz) & seeds MongoDB
├── requirements.txt                       # UTF-8 Python dependency list
├── Dockerfile.backend                     # Python 3.12-slim + CPU-only torch + builds UNSW artifacts & RAG cache
├── Dockerfile.frontend                    # Multi-stage Node 22 Vite build + Nginx
├── docker-compose.yml                     # mongo:7 + backend + frontend (requires JWT_SECRET)
├── .dockerignore                          # Excludes venv, node_modules, .git, raw CSVs, local caches
├── .env.example                           # Environment variable template
├── trustflow/                             # Shared core package
│   ├── preprocessing.py                   # Train-fitted UNSW-NB15 transforms
│   ├── schemas.py                         # UNSWReducedFeatures Pydantic model + CSV validator
│   ├── routing.py                         # 3-way routing, Platt/Isotonic applier & <=2% error fallback to HUMAN_REVIEW
│   ├── rag.py                             # Precomputed NumPy RAG matrix, LLM fallback, check_explanation_grounding
│   └── seeding.py                         # Automatic train-only UNSW historical_cases seeder
├── scripts/
│   ├── prepare_unsw_nb15.py               # Deduplication, 40k stratified subsample/split, TRAIN-only top-12 selection
│   ├── run_experiments.py                 # 6-model comparison, ablation, Platt/Isotonic calibration, routing & overlap eval
│   ├── evaluate_rag.py                    # UNSW train-only RAG R0/R1/R2 & live grounding evaluation
│   └── create_admin.py                    # CLI helper to create/promote an admin user
├── data/unsw_nb15/
│   ├── README.md
│   └── splits/                            # train.csv (28,000), val.csv (6,000), test.csv (6,000)
├── artifacts/
│   ├── rag_eval.json                      # R0 vs R1 vs R2 P@k, random baseline, similarity & grounding pass rates
│   └── unsw_nb15/                         # dataset_summary.json, experiments.json, calibration_results.json, routing_eval.json, *.joblib
├── tests/
│   └── test_trustflow.py                  # 16 unit & integration tests
├── docs/
│   └── EXPERIMENTS.md                     # Measured tables & reproduction commands
└── frontend/                              # React 19 + Vite + Tailwind (#2C2A4A primary / #E5E3F8 secondary)
    └── src/                               # App, Auth, Dashboard, SubmitCase, DecisionResult, ReviewQueue, CaseHistory, ModelEvaluation, Settings
```

---

## 4. Roles, Security & Live Grounding

- **Startup Secret Enforcement**: `main.py` refuses to start unless `JWT_SECRET` is set and at least 32 bytes long.
- **Roles (`analyst` / `admin`)**:
  - Public `POST /signup` creates `analyst` users.
  - `GET /me` returns `{username, role}` to drive UI state.
  - `PUT /settings` and `DELETE /case/{case_id}` enforce `require_admin` (`403 Forbidden` for analysts).
- **Live Grounding Checks**: Every `available` explanation from `/predict` or `/case/{case_id}/explain` runs through `check_explanation_grounding()`, persisting `explanation_grounded` (`bool | None`) and `grounding_check`, and rendering a `"Grounded"` or `"Grounding Flagged"` badge in `DecisionResult.jsx` and `ReviewQueue.jsx`.

---

## 5. Verification

- **Tests**: `tests/test_trustflow.py` covers auth/RBAC, required `JWT_SECRET`, CSV validation & size/row limits, `persist=true` CSV + `/case/{id}/explain`, all 3 routing outcomes, `HUMAN_REVIEW` fallback when no threshold meets the error cap, repeat-review `409` blocking, LLM failure resilience, and live grounding flagging.
- **Measured Artifacts**: See [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) for all model, calibration, routing, overlap, and RAG metrics.
