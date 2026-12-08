# TrustFlow AI

**TrustFlow AI** is an explainable, human-in-the-loop (HITL) cybersecurity event triage platform built with **FastAPI**, **React + Vite**, **MongoDB**, **XGBoost / Random Forest / Logistic Regression**, **probability calibration**, and **precomputed-matrix semantic RAG**.

---

## Problem Statement

Automated intrusion classifiers face a precision–recall dilemma: auto-blocking everything risks false positives on benign traffic, while auto-clearing risks missed attacks. TrustFlow AI replaces binary automation with **calibrated confidence-based three-way routing**:
- **`AUTO_CLEAR`** (`calibrated_prob < low_threshold`): high-confidence normal events cleared automatically.
- **`HUMAN_REVIEW`** (`low_threshold <= calibrated_prob <= high_threshold`): ambiguous events queued for SOC analyst classification.
- **`AUTO_ESCALATE`** (`calibrated_prob > high_threshold`): high-confidence attacks escalated immediately.

Every single-event analysis is paired with a **grounded LLM explanation** citing top-5 retrieved historical cases (with their actual feature values) via `all-MiniLM-L6-v2` cosine similarity—while gracefully falling back to `"explanation unavailable"` if an LLM provider fails.

---

## Architecture

```mermaid
flowchart LR
    UI["React + Vite Frontend<br/>(Dashboard, Submit/CSV, Review, History, Eval, Settings)"] --> API["FastAPI Backend<br/>(JWT Auth, Shared Preprocessing & Routing)"]
    API --> ML["Calibrated ML Pipeline<br/>(UNSW-NB15 XGBoost+Isotonic / Demo XGBoost)"]
    API --> RAG["Precomputed RAG Matrix<br/>(all-MiniLM-L6-v2 NumPy Dot Product)"]
    API --> LLM["LLM Grounding Layer<br/>(Groq / OpenAI / Anthropic + Fallback)"]
    API --> DB[("MongoDB<br/>users, cases, historical_cases, settings")]
```

---

## Datasets & Limitations

| Dataset | Role | Size & Balance | Key Limitations |
| :--- | :--- | :--- | :--- |
| **UNSW-NB15** (`data/unsw_nb15/splits/`) | Primary real-data ML, calibration, routing & CSV pipeline | `257,673` raw → `153,684` deduplicated → **40,000** stratified (`28k/6k/6k`, 44.3% Attack) | 2015 IXIA cyber-range testbed; `service == '-'` in 54.8% of raw rows; 103,989 duplicate feature rows removed before splitting; 12 top TRAIN-selected features used for the interactive/CSV schema |
| **Synthetic Demo** (`trustflow_cybersecurity_event_dataset_2000_full.csv`) | Original 12-feature demo form & 2,000-case RAG corpus | `2,000` rows (`1,400` Normal / `600` Attack), 390 `NaN` values | Likely synthetic benchmark with weak feature signal (Test F1 = `0.4125`, ROC-AUC = `0.6594`); kept separate from UNSW-NB15 with no fake feature mapping |

Detailed dataset documentation: [data/unsw_nb15/README.md](file:///C:/Users/HP/OneDrive/Desktop/Tanishka/TrustFlow%20AI/data/unsw_nb15/README.md).

---

## Summary of Measured Results

Full reproducible experiment tables, confusion matrices, ablations, and commands are in [docs/EXPERIMENTS.md](file:///C:/Users/HP/OneDrive/Desktop/Tanishka/TrustFlow%20AI/docs/EXPERIMENTS.md).

- **UNSW-NB15 Model Selection** (`artifacts/unsw_nb15/experiments.json`):
  - **XGBoost (Unbalanced)** achieved highest validation F1 (`0.8909`) and **Test Accuracy `0.8992`, F1 `0.8853`, ROC-AUC `0.9735`, PR-AUC `0.9680`** on the 12 TRAIN-selected features (vs. Logistic Regression Balanced `F1 = 0.7922`, `PR-AUC = 0.7552`, and Random Forest Balanced `F1 = 0.8859`, `PR-AUC = 0.9637`).
  - Full 42-feature XGBoost reached `F1 = 0.8926`, showing the 12-feature reduced schema retains ~99.2% of full-feature F1.
- **Calibration** (`artifacts/unsw_nb15/calibration_results.json`):
  - **Isotonic regression** (fit on validation only) reduced Test Brier score from `0.0658` → `0.0657` and Test ECE from `0.0150` → **`0.0125`**.
- **Confidence Routing Trade-Off** (`artifacts/unsw_nb15/routing_eval.json`):
  - Under the validation rule (`max automation` with `automated_error_rate <= 2.0%`), thresholds **`low = 0.20`**, **`high = 0.75`** achieved:
    - **Validation (`6,000`)**: `75.28%` automated (`24.72%` human review), `1.99%` automated error (`19` false clears, `71` false escalates).
    - **Test (`6,000`, evaluated once)**: **`75.90%` automated** (`24.10%` human review), **`1.69%` automated error** (`17` false clears = `0.68%` of cleared, `60` false escalates = `2.95%` of escalated).
- **RAG Retrieval & Grounding** (`artifacts/rag_eval.json`):
  - Comparing `R0` (no retrieval), `R1` (`top-3`), and `R2` (`top-5`) over 400 held-out queries: `R2` achieved `precision@5 = 0.5915`, `mean_similarity = 0.9963`, and `100%` rule-based grounding pass rate over 10 sampled LLM calls per mode (`80%–100%` LLM availability).

---

## Setup & Running

### Option 1: Docker Compose (Recommended)
1. Copy `.env.example` to `.env` and set your secrets (`GROQ_API_KEY` or `OPENAI_API_KEY` / `ANTHROPIC_API_KEY`, plus `JWT_SECRET`):
   ```bash
   cp .env.example .env
   ```
2. Build and start MongoDB, FastAPI backend (`:8000`), and React/Nginx frontend (`:5173`):
   ```bash
   docker compose up --build
   ```
3. (Optional) Seed historical RAG embeddings into MongoDB:
   ```bash
   docker compose exec backend python populate_db.py
   ```

### Option 2: Local Development (Windows PowerShell)
```powershell
# 1. Backend
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn main:app --reload

# 2. Frontend (separate terminal)
cd frontend
npm install
npm run dev
```
Open `http://localhost:5173`, sign up, and log in.

---

## Testing & CI
- Run unit & integration tests (requires MongoDB on `MONGO_URI`):
  ```powershell
  .\venv\Scripts\python.exe -m unittest -v tests\test_trustflow.py
  ```
- Frontend checks:
  ```powershell
  cd frontend
  npm run lint
  npm run build
  ```
- GitHub Actions CI ([.github/workflows/ci.yml](file:///C:/Users/HP/OneDrive/Desktop/Tanishka/TrustFlow%20AI/.github/workflows/ci.yml)) runs backend tests against a `mongo:7` service container plus frontend `oxlint` and `vite build` on every push and PR.

---

## Honest Limitations & Future Work
- **No Production / Real-User Claims**: This is a research/engineering prototype evaluated on benchmark datasets; no live enterprise SOC traffic or human analyst latency studies have been conducted.
- **Tabular Embedding Saturation**: `all-MiniLM-L6-v2` on raw `"key: value"` numeric strings produces high cosine similarities (`~0.996`) with moderate label agreement (`P@5 = 0.5915`); domain-specific tabular distance metrics (e.g., scaled feature k-NN or learned embeddings) would improve retrieval precision.
- **No Automated Continual Retraining**: Human review decisions in `db.cases` update live metrics and audit history, but do not automatically retrain models or re-index `db.historical_cases`.
- **Docker Build Untested Locally**: `Dockerfile.backend`, `Dockerfile.frontend`, and `docker-compose.yml` were authored and checked statically, not executed against a local Docker daemon.
