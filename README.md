# TrustFlow AI

**TrustFlow AI** is an explainable, human-in-the-loop (HITL) cybersecurity event triage platform built on **UNSW-NB15** with **FastAPI**, **React + Vite**, **MongoDB**, **XGBoost / Random Forest / Logistic Regression**, **Isotonic probability calibration**, and **precomputed-matrix semantic RAG**.

---

## Problem Statement

Automated intrusion classifiers face a precision–recall dilemma: auto-blocking everything risks false positives on benign traffic, while auto-clearing risks missed attacks. TrustFlow AI replaces binary automation with **calibrated confidence-based three-way routing**:

- **`AUTO_CLEAR`** (`calibrated_prob < low_threshold`): high-confidence normal events cleared automatically.
- **`HUMAN_REVIEW`** (`low_threshold <= calibrated_prob <= high_threshold`): uncertain events queued for analyst classification.
- **`AUTO_ESCALATE`** (`calibrated_prob > high_threshold`): high-confidence attacks escalated immediately.

Single-event predictions (and on-demand explanations for CSV batch cases) retrieve the top-5 most similar **UNSW-NB15 training** events using `all-MiniLM-L6-v2` cosine similarity, generate an explanation strictly from those retrieved cases, run `check_explanation_grounding` on every live response to flag ungrounded claims, and gracefully fall back to `"Explanation unavailable"` if an LLM provider fails.

---

## Architecture

```mermaid
flowchart LR
    UI["React + Vite Frontend<br/>(Dashboard, Submit/CSV, Review, History, Eval, Settings)"] --> API["FastAPI Backend<br/>(JWT Auth, RBAC, Validation, CSV Limits)"]
    API --> ML["Calibrated ML Pipeline<br/>(UNSW-NB15 XGBoost + Isotonic Calibration)"]
    API --> RAG["Precomputed RAG Matrix<br/>(UNSW Train-Only all-MiniLM-L6-v2 Dot Product)"]
    API --> LLM["LLM + Live Grounding Check<br/>(Groq / OpenAI / Anthropic + Flagging)"]
    API --> DB[("MongoDB<br/>users, cases, historical_cases, settings")]
```

---

## Dataset & Limitations

TrustFlow AI uses **UNSW-NB15** exclusively (`data/unsw_nb15/splits/`):
- **Raw Combined**: `257,673` rows (`82,332` + `175,341`), 45 columns (`id` and `attack_cat` dropped to avoid index/target leakage).
- **Deduplication & Subsampling**: Removed `103,989` exact duplicate feature rows (`153,684` unique), then took a stratified `40,000`-row subsample (`random_state=42`, `55.73%` Normal / `44.27%` Attack) split 70/15/15:
  - Train: `28,000` (`15,604` Normal / `12,396` Attack)
  - Validation: `6,000` (`3,343` Normal / `2,657` Attack)
  - Test: `6,000` (`3,344` Normal / `2,656` Attack)
- **TRAIN-Only Feature Selection**: Top 12 features selected strictly by Random Forest importance on `train.csv`:
  `sttl`, `ct_state_ttl`, `tcprtt`, `dttl`, `ct_srv_dst`, `ackdat`, `dload`, `ct_dst_src_ltm`, `synack`, `dinpkt`, `sbytes`, `rate`.
- **12-Feature Cross-Split Duplicate Note**: Because deduplication ran on all 42 raw features before splitting, `409` validation rows and `413` test rows share an identical 12-feature vector with a training row. Both full-split and duplicate-excluded metrics are reported in [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md).

See [data/unsw_nb15/README.md](data/unsw_nb15/README.md) for complete dataset details.

---

## Summary of Measured Results

Full experiment tables, confusion matrices, ablations, and commands are in [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md).

- **Model Selection** (`artifacts/unsw_nb15/experiments.json`):
  - **XGBoost (Unbalanced)** achieved highest validation F1 (`0.8909`) and **Test Accuracy `0.8992`, F1 `0.8853`, ROC-AUC `0.9735`, PR-AUC `0.9680`** on the 12-feature schema (without 12-feature train duplicates: `Test F1 = 0.8811`, `ROC-AUC = 0.9730`).
- **Calibration** (`artifacts/unsw_nb15/calibration_results.json`):
  - **Isotonic regression** (fit on validation only) achieved lowest validation Brier (`0.0659`, ECE `0.0001`) and Test ECE **`0.0125`** (Test Brier `0.0657`).
- **Confidence Routing Trade-Off** (`artifacts/unsw_nb15/routing_eval.json`):
  - Validation rule (`max automation` with `automated_error_rate <= 2.0%`; otherwise `100% HUMAN_REVIEW`) selected **`low = 0.20`**, **`high = 0.75`**:
    - **Validation (`6,000`)**: `75.28%` automated, `1.99%` automated error (`19` false clears, `71` false escalates).
    - **Test (`6,000`, evaluated once)**: **`75.90%` automated**, **`1.69%` automated error** (`17` false clears = `0.68%` of cleared, `60` false escalates = `2.95%` of escalated). Excluding the `413` train-12-feature duplicates: `76.02%` automated, `1.81%` automated error.
- **RAG Retrieval & Grounding** (`artifacts/rag_eval.json`):
  - Evaluated on `2,000` UNSW train index vectors vs. `490` held-out UNSW validation queries (`10` overlapping 12-feature queries excluded; random-retrieval baseline `P@k = 0.5070`):
    - `R0_no_retrieval`: `10/10` LLM available, `10/10` (`100%`) grounded.
    - `R1_top3`: `P@3 = 0.7952`, `mean_similarity = 0.9961`, `10/10` LLM available, `9/10` (`90%`) grounded.
    - `R2_top5`: `P@5 = 0.7943`, `mean_similarity = 0.9959`, `10/10` LLM available, `9/10` (`90%`) grounded.

---

## Security, Roles & Operational Controls

- **Required `JWT_SECRET`**: FastAPI startup fails immediately if `JWT_SECRET` is unset or shorter than 32 bytes.
- **Role-Based Access Control (`analyst` / `admin`)**:
  - Public `/signup` always creates `analyst` accounts.
  - Only `admin` users can modify thresholds (`PUT /settings`) or delete cases (`DELETE /case/{case_id}`).
  - Create or promote an admin with `python scripts/create_admin.py --username <user> --password <pass>` or set `ADMIN_USERNAME` / `ADMIN_PASSWORD` in `.env`.
- **Audit & Repeat-Review Protection**: `/human-decision` records `reviewed_by` and `reviewed_at`, and rejects duplicate review attempts (`409 Conflict`).
- **CSV Batch Limits & On-Demand Explanations**: `POST /predict-csv` enforces `MAX_CSV_BYTES` (default 2 MB) and `MAX_CSV_ROWS` (default 1,000 rows), persists valid rows by default (`persist=true`), and lets analysts trigger RAG + LLM explanation per case via `POST /case/{case_id}/explain`.

---

## Setup & Running

### Option 1: Docker Compose
1. Copy [.env.example](.env.example) to `.env` and set a 32+ byte `JWT_SECRET` plus an LLM API key (`GROQ_API_KEY`, `OPENAI_API_KEY`, or `ANTHROPIC_API_KEY`):
   ```bash
   cp .env.example .env
   ```
2. Build and start MongoDB, FastAPI backend (`:8000`), and React/Nginx frontend (`:5173`):
   ```bash
   docker compose up --build
   ```
   The backend image builds UNSW-NB15 model/calibrator artifacts and train-only RAG seed caches during `docker build`, and automatically seeds MongoDB on startup.

### Option 2: Local Development (Windows PowerShell)
```powershell
# 1. Backend
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
# Set MONGO_URI, JWT_SECRET (>=32 bytes), and GROQ_API_KEY in .env
uvicorn main:app --reload

# 2. Frontend (separate terminal)
cd frontend
npm install
npm run dev
```

---

## Testing & CI
- Backend unit & integration tests (requires MongoDB on `MONGO_URI` and `JWT_SECRET` >= 32 bytes):
  ```powershell
  .\venv\Scripts\python.exe -m unittest -v tests\test_trustflow.py
  ```
- Frontend lint & build:
  ```powershell
  cd frontend
  npm run lint
  npm run build
  ```
- GitHub Actions CI ([.github/workflows/ci.yml](.github/workflows/ci.yml)) runs Python 3.12 backend tests against `mongo:7` plus Node 22 frontend lint and Vite build on every push/PR.

---

## Honest Limitations & Future Work
- **No Production / Real-User Claims**: Evaluated on the 2015 UNSW-NB15 cyber-range benchmark; no live enterprise SOC deployment or analyst latency study has been conducted.
- **No Continual Model Retraining**: Analyst decisions in `db.cases` update live metrics and audit logs, but do not automatically retrain XGBoost or re-index `db.historical_cases`.
- **Embedding Saturation on Key-Value Strings**: `all-MiniLM-L6-v2` produces high baseline cosine similarities (`~0.996`) on tabular key-value strings; normalized numeric k-NN or learned tabular encoders could further improve retrieval discrimination.
