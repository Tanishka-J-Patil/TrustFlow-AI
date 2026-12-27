from __future__ import annotations

import datetime
import io
import json
import os
import sys
import uuid
from typing import Any, Dict, List, Literal, Optional, Union

import joblib
import jwt
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, File, HTTPException, Query, UploadFile, Body
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import OAuth2PasswordBearer, OAuth2PasswordRequestForm
from passlib.context import CryptContext
from pydantic import BaseModel
from pymongo import MongoClient

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from trustflow.preprocessing import preprocess_demo_df, transform_unsw_df
from trustflow.rag import (
    RAGEngine,
    generate_grounded_explanation,
    load_embedding_model,
    sanitize_json_value,
)
from trustflow.routing import apply_calibrator_probs, route_probability
from trustflow.schemas import (
    EventFeatures,
    UNSWReducedFeatures,
    get_required_columns,
    validate_csv_dataframe,
)
from trustflow.seeding import seed_historical_cases

load_dotenv(os.path.join(ROOT_DIR, ".env"))

app = FastAPI(title="TrustFlow AI")

# CORS setup
cors_origins = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:3000",
    "http://127.0.0.1:3000",
]
if os.getenv("FRONTEND_ORIGIN"):
    cors_origins.append(os.getenv("FRONTEND_ORIGIN"))

app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

SECRET_KEY = os.getenv("JWT_SECRET", "trustflow-dev-jwt-secret-key-2026-min32bytes")
ALGORITHM = "HS256"
pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="login")


def _utc_now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat().replace("+00:00", "Z")


def _truncate_password(password: str) -> str:
    return password.encode("utf-8")[:72].decode("utf-8", errors="ignore")


def verify_password(plain_password: str, hashed_password: str) -> bool:
    return pwd_context.verify(_truncate_password(plain_password), hashed_password)


def get_password_hash(password: str) -> str:
    return pwd_context.hash(_truncate_password(password))


def get_current_user(token: str = Depends(oauth2_scheme)) -> str:
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        username: Optional[str] = payload.get("sub")
        if username is None:
            raise HTTPException(status_code=401, detail="Invalid authentication")
    except jwt.PyJWTError:
        raise HTTPException(status_code=401, detail="Invalid authentication")
    return username


class UserCreate(BaseModel):
    username: str
    password: str


class HumanDecisionRequest(BaseModel):
    case_id: str
    human_decision: Literal["Attack", "Normal"]


# MongoDB connection
mongo_uri = os.getenv("MONGO_URI", "mongodb://localhost:27017")
client = MongoClient(mongo_uri)
db = client.trustflow


# Load Demo ML artifacts
try:
    xgb_model = joblib.load(os.path.join(ROOT_DIR, "xgb_model.joblib"))
    rf_model = joblib.load(os.path.join(ROOT_DIR, "rf_model.joblib"))
    with open(os.path.join(ROOT_DIR, "preprocessing_params.json"), "r") as f:
        demo_params = json.load(f)
    imputation_values = demo_params["imputation_values"]
    outlier_bounds = demo_params["outlier_bounds"]
    best_model_name = demo_params.get("best_model_name", "XGBoost")
    demo_expected_cols = demo_params.get("expected_columns")

    demo_cal_path = os.path.join(ROOT_DIR, "calibrator_demo.joblib")
    if os.path.exists(demo_cal_path):
        demo_cal_bundle = joblib.load(demo_cal_path)
        demo_cal_method = demo_cal_bundle.get("method", "raw")
        demo_cal_obj = demo_cal_bundle.get("calibrator")
    else:
        demo_cal_method = "raw"
        demo_cal_obj = None
except Exception as e:
    raise RuntimeError("Could not load Demo ML models. Ensure you run ml_pipeline.py first.") from e


# Load UNSW-NB15 ML artifacts (optional at import until scripts/run_experiments.py is run)
UNSW_DIR = os.path.join(ROOT_DIR, "artifacts", "unsw_nb15")
unsw_artifacts: Dict[str, Any] = {"available": False}


def _load_unsw_artifacts() -> None:
    model_path = os.path.join(UNSW_DIR, "best_reduced_model.joblib")
    prep_path = os.path.join(UNSW_DIR, "preprocessing_reduced.json")
    cal_path = os.path.join(UNSW_DIR, "calibrator.joblib")
    exp_path = os.path.join(UNSW_DIR, "experiments.json")
    route_path = os.path.join(UNSW_DIR, "routing_eval.json")
    if not (os.path.exists(model_path) and os.path.exists(prep_path)):
        return
    with open(prep_path, "r") as f:
        prep_params = json.load(f)
    exp_meta = {}
    if os.path.exists(exp_path):
        with open(exp_path, "r") as f:
            exp_meta = json.load(f)
    route_meta = {}
    if os.path.exists(route_path):
        with open(route_path, "r") as f:
            route_meta = json.load(f)
    cal_bundle = joblib.load(cal_path) if os.path.exists(cal_path) else {"method": "raw", "calibrator": None}

    unsw_artifacts.update({
        "available": True,
        "model": joblib.load(model_path),
        "prep_params": prep_params,
        "cal_method": cal_bundle.get("method", "raw"),
        "cal_obj": cal_bundle.get("calibrator"),
        "model_name": exp_meta.get("best_reduced_model_name", "UNSW-NB15 Model"),
        "needs_scaling": bool(exp_meta.get("best_reduced_needs_scaling", False)),
        "feature_importances": exp_meta.get("best_reduced_feature_importances", {}),
        "low_threshold": float(route_meta.get("selected_low_threshold", 0.20)),
        "high_threshold": float(route_meta.get("selected_high_threshold", 0.75)),
    })


_load_unsw_artifacts()

# Precompute separate train-only RAG embedding matrices per dataset
rag_shared_model = load_embedding_model("all-MiniLM-L6-v2")
rag_engines: Dict[str, RAGEngine] = {
    "unsw_nb15": RAGEngine("all-MiniLM-L6-v2", model=rag_shared_model, dataset="unsw_nb15"),
    "demo": RAGEngine("all-MiniLM-L6-v2", model=rag_shared_model, dataset="demo"),
}
rag_engine = rag_engines["unsw_nb15"]


def init_rag_engines(target_db: Any = None, force_reseed: bool = False) -> Dict[str, int]:
    """Ensure train-only historical cases are seeded in MongoDB and load separate RAG matrices."""
    active_db = target_db if target_db is not None else db
    seed_historical_cases(active_db, model=rag_shared_model, force_reseed=force_reseed)
    loaded: Dict[str, int] = {}
    for ds, engine in rag_engines.items():
        loaded[ds] = engine.load_from_collection(active_db.historical_cases, dataset=ds)
    return loaded


try:
    init_rag_engines(db)
except Exception:
    pass


def _get_thresholds(dataset: str = "unsw_nb15") -> tuple[float, float]:
    settings = db.settings.find_one({"dataset": dataset})
    if not settings:
        # Backward-compat check only if legacy untagged doc exists and dataset is unsw_nb15
        settings = db.settings.find_one({"dataset": {"$exists": False}}) or {}
    if dataset == "unsw_nb15" and unsw_artifacts.get("available"):
        default_low = unsw_artifacts["low_threshold"]
        default_high = unsw_artifacts["high_threshold"]
    else:
        default_low = float(demo_params.get("low_threshold", 0.0))
        default_high = float(demo_params.get("high_threshold", 1.0))
    low_t = float(settings.get("low_threshold", default_low))
    high_t = float(settings.get("high_threshold", default_high))
    return low_t, high_t


def _get_top_features(dataset: str = "unsw_nb15") -> List[Dict[str, Any]]:
    if dataset == "unsw_nb15" and unsw_artifacts.get("available"):
        fi = unsw_artifacts.get("feature_importances") or {}
        sorted_fi = sorted(fi.items(), key=lambda x: x[1], reverse=True)[:5]
        return [{"feature": k, "importance": float(v)} for k, v in sorted_fi]

    metrics_doc = db.model_metrics.find_one(
        {"model_name": {"$in": [best_model_name, f"{best_model_name} (Balanced)"]}},
        sort=[("evaluated_at", -1)],
    )
    fi = metrics_doc.get("feature_importances") if metrics_doc else None
    if not fi:
        try:
            with open(os.path.join(ROOT_DIR, "metrics.json"), "r") as f:
                local_metrics = json.load(f)
            metric_key = "rf" if best_model_name == "Random Forest" else "xgb"
            fi = local_metrics.get(metric_key, {}).get("feature_importances")
        except Exception:
            fi = None
    if not fi:
        return []
    sorted_fi = sorted(fi.items(), key=lambda x: x[1], reverse=True)[:5]
    return [{"feature": k, "importance": float(v)} for k, v in sorted_fi]


def _predict_batch_and_route(
    records: List[Dict[str, Any]],
    dataset: str = "unsw_nb15",
) -> Dict[str, Any]:
    """Single shared preprocessing + calibration + routing path for single & CSV batch inference."""
    df_raw = pd.DataFrame(records)
    low_t, high_t = _get_thresholds(dataset)

    if dataset == "unsw_nb15":
        if not unsw_artifacts.get("available"):
            raise HTTPException(
                status_code=503,
                detail="UNSW-NB15 model artifacts are not available. Run scripts/run_experiments.py first.",
            )
        X_proc = transform_unsw_df(
            df_raw,
            unsw_artifacts["prep_params"],
            scale=unsw_artifacts["needs_scaling"],
        )
        raw_probs = unsw_artifacts["model"].predict_proba(X_proc)[:, 1]
        cal_method = unsw_artifacts["cal_method"]
        cal_probs = apply_calibrator_probs(raw_probs, unsw_artifacts["cal_obj"], method=cal_method)
        model_label = unsw_artifacts["model_name"]
    else:
        is_rf = best_model_name == "Random Forest"
        model = rf_model if is_rf else xgb_model
        exp_cols = list(model.feature_names_in_) if hasattr(model, "feature_names_in_") else demo_expected_cols
        X_proc = preprocess_demo_df(
            df_raw,
            imputation_values=imputation_values,
            outlier_bounds=outlier_bounds,
            for_rf=is_rf,
            expected_columns=exp_cols,
        )
        raw_probs = model.predict_proba(X_proc)[:, 1]
        cal_method = demo_cal_method
        cal_probs = apply_calibrator_probs(raw_probs, demo_cal_obj, method=cal_method)
        model_label = best_model_name

    items = []
    for rec, raw_p, cal_p in zip(records, raw_probs, cal_probs):
        cal_f = float(cal_p)
        routing, pred_label = route_probability(cal_f, low_t, high_t)
        items.append({
            "input_data": rec,
            "raw_probability": float(raw_p),
            "attack_probability": cal_f,
            "calibrator_used": cal_method,
            "routing_decision": routing,
            "predicted_label": pred_label,
        })

    return {
        "dataset": dataset,
        "model_used": model_label,
        "calibrator_used": cal_method,
        "low_threshold": low_t,
        "high_threshold": high_t,
        "items": items,
    }


@app.post("/signup")
def signup(user: UserCreate):
    if db.users.find_one({"username": user.username}):
        raise HTTPException(status_code=400, detail="Username already exists")
    hashed_pwd = get_password_hash(user.password)
    db.users.insert_one({"username": user.username, "hashed_password": hashed_pwd})
    return {"status": "success"}


@app.post("/login")
def login(form_data: OAuth2PasswordRequestForm = Depends()):
    user = db.users.find_one({"username": form_data.username})
    if not user or not verify_password(form_data.password, user["hashed_password"]):
        raise HTTPException(status_code=401, detail="Incorrect username or password")

    token = jwt.encode(
        {
            "sub": user["username"],
            "exp": datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(hours=24),
        },
        SECRET_KEY,
        algorithm=ALGORITHM,
    )
    return {"access_token": token, "token_type": "bearer"}


@app.get("/schemas")
def get_schemas(user: str = Depends(get_current_user)):
    unsw_schema = unsw_artifacts.get("prep_params", {}).get("validation_schema", {}) if unsw_artifacts.get("available") else {}
    return {
        "demo": {
            "columns": get_required_columns("demo"),
            "available": True,
            "example": EventFeatures(
                network_bytes=5000,
                connection_duration_sec=120,
                failed_login_count=0,
                unique_ports_contacted=1,
                outbound_connections=2,
                unusual_login_hour=0,
                payload_size_kb=15.5,
                reputation_score=80,
                previous_incidents=0,
                connection_frequency=0.5,
                protocol_type="TCP",
                is_foreign_location=0,
            ).model_dump(),
        },
        "unsw_nb15": {
            "columns": get_required_columns("unsw_nb15"),
            "available": bool(unsw_artifacts.get("available")),
            "fields": unsw_schema,
            "example": {k: v.get("example", 0) for k, v in unsw_schema.items()} if unsw_schema else {},
        },
    }


def _create_single_case(record: Dict[str, Any], dataset: str) -> Dict[str, Any]:
    batch_out = _predict_batch_and_route([record], dataset=dataset)
    item = batch_out["items"][0]

    engine = rag_engines.get(dataset)
    if engine is None:
        raise HTTPException(status_code=400, detail=f"Unsupported dataset: {dataset}")
    if engine.embedding_matrix is None:
        try:
            init_rag_engines(db)
        except Exception:
            pass

    similar_cases, relevance = engine.retrieve(record, top_k=5)
    explanation, explanation_status = generate_grounded_explanation(
        prediction=item["predicted_label"],
        evidence=similar_cases,
        query_features=record,
        attack_probability=item["attack_probability"],
    )

    top_features = _get_top_features(dataset)
    case_id = f"CASE_{uuid.uuid4().hex[:8].upper()}"

    result = {
        "case_id": case_id,
        "dataset": dataset,
        "input_data": record,
        "raw_probability": item["raw_probability"],
        "attack_probability": item["attack_probability"],
        "calibrator_used": item["calibrator_used"],
        "low_threshold": batch_out["low_threshold"],
        "high_threshold": batch_out["high_threshold"],
        "model_used": batch_out["model_used"],
        "routing_decision": item["routing_decision"],
        "predicted_label": item["predicted_label"],
        "top_contributing_features": top_features,
        "similar_cases": similar_cases,
        "evidence_relevance": relevance,
        "explanation": explanation,
        "explanation_status": explanation_status,
        "human_decision": None,
        "created_at": _utc_now_iso(),
        "reviewed_at": None,
    }

    db.cases.insert_one(result)
    result.pop("_id", None)
    return sanitize_json_value(result)


@app.post("/predict")
def predict_event(
    data: Union[UNSWReducedFeatures, EventFeatures],
    user: str = Depends(get_current_user),
):
    dataset = "unsw_nb15" if isinstance(data, UNSWReducedFeatures) else "demo"
    return _create_single_case(data.model_dump(), dataset=dataset)


@app.post("/predict-unsw")
def predict_unsw_event(data: UNSWReducedFeatures, user: str = Depends(get_current_user)):
    return _create_single_case(data.model_dump(), dataset="unsw_nb15")


@app.post("/predict-csv")
async def predict_csv(
    file: UploadFile = File(...),
    dataset: Literal["demo", "unsw_nb15"] = Query("unsw_nb15"),
    persist: bool = Query(False),
    user: str = Depends(get_current_user),
):
    raw_bytes = await file.read()
    if not raw_bytes or not raw_bytes.strip():
        raise HTTPException(status_code=400, detail="Uploaded CSV file is empty.")

    try:
        df = pd.read_csv(io.BytesIO(raw_bytes))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not parse CSV file: {str(exc)}")

    if df.empty:
        raise HTTPException(status_code=400, detail="Uploaded CSV contains headers but zero data rows.")

    try:
        valid_indices, valid_records, row_errors = validate_csv_dataframe(df, dataset=dataset)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    error_map = {e["row_index"]: e["errors"] for e in row_errors}

    batch_out = None
    if valid_records:
        batch_out = _predict_batch_and_route(valid_records, dataset=dataset)

    valid_map: Dict[int, Dict[str, Any]] = {}
    if batch_out:
        top_features = _get_top_features(dataset)
        for row_idx, item in zip(valid_indices, batch_out["items"]):
            case_id = f"CASE_{uuid.uuid4().hex[:8].upper()}"
            row_res = {
                "row_index": row_idx,
                "status": "ok",
                "case_id": case_id,
                "dataset": dataset,
                "input_data": item["input_data"],
                "raw_probability": item["raw_probability"],
                "attack_probability": item["attack_probability"],
                "calibrator_used": item["calibrator_used"],
                "routing_decision": item["routing_decision"],
                "predicted_label": item["predicted_label"],
            }
            if persist:
                db_doc = {
                    **row_res,
                    "low_threshold": batch_out["low_threshold"],
                    "high_threshold": batch_out["high_threshold"],
                    "model_used": batch_out["model_used"],
                    "top_contributing_features": top_features,
                    "similar_cases": [],
                    "evidence_relevance": 0.0,
                    "explanation": "Explanation unavailable: batch CSV mode skips per-row LLM generation.",
                    "explanation_status": "unavailable",
                    "human_decision": None,
                    "created_at": _utc_now_iso(),
                    "reviewed_at": None,
                }
                db.cases.insert_one(db_doc)
            valid_map[row_idx] = row_res

    combined_results = []
    counts = {"AUTO_CLEAR": 0, "HUMAN_REVIEW": 0, "AUTO_ESCALATE": 0}
    for row_idx in range(1, len(df) + 1):
        if row_idx in valid_map:
            r_obj = valid_map[row_idx]
            counts[r_obj["routing_decision"]] += 1
            combined_results.append(r_obj)
        else:
            combined_results.append({
                "row_index": row_idx,
                "status": "error",
                "errors": error_map.get(row_idx, ["Invalid row"]),
            })

    low_t, high_t = _get_thresholds(dataset)
    return sanitize_json_value({
        "dataset": dataset,
        "model_used": batch_out["model_used"] if batch_out else (unsw_artifacts.get("model_name") if dataset == "unsw_nb15" else best_model_name),
        "calibrator_used": batch_out["calibrator_used"] if batch_out else (unsw_artifacts.get("cal_method", "raw") if dataset == "unsw_nb15" else demo_cal_method),
        "low_threshold": low_t,
        "high_threshold": high_t,
        "summary": {
            "total_rows": len(df),
            "valid_rows": len(valid_records),
            "invalid_rows": len(row_errors),
            "auto_clear": counts["AUTO_CLEAR"],
            "human_review": counts["HUMAN_REVIEW"],
            "auto_escalate": counts["AUTO_ESCALATE"],
        },
        "results": combined_results,
    })


@app.get("/review-queue")
def get_review_queue(user: str = Depends(get_current_user)):
    cases = list(db.cases.find({"routing_decision": "HUMAN_REVIEW", "human_decision": None}).sort("created_at", -1))
    sanitized = []
    for c in cases:
        c.pop("_id", None)
        sanitized.append(sanitize_json_value(c))
    return sanitized


@app.post("/human-decision")
def submit_human_decision(req: HumanDecisionRequest, user: str = Depends(get_current_user)):
    res = db.cases.update_one(
        {"case_id": req.case_id},
        {"$set": {
            "human_decision": req.human_decision,
            "reviewed_at": _utc_now_iso(),
        }},
    )
    if res.matched_count == 0:
        raise HTTPException(status_code=404, detail="Case not found")
    return {"status": "success"}


@app.get("/metrics")
def get_metrics(user: str = Depends(get_current_user)):
    total_cases = db.cases.count_documents({})
    auto_cleared = db.cases.count_documents({"routing_decision": "AUTO_CLEAR"})
    auto_escalated = db.cases.count_documents({"routing_decision": "AUTO_ESCALATE"})
    human_review = db.cases.count_documents({"routing_decision": "HUMAN_REVIEW"})

    automation_rate = (auto_cleared + auto_escalated) / total_cases if total_cases > 0 else 0.0
    human_rate = human_review / total_cases if total_cases > 0 else 0.0

    reviewed = list(db.cases.find({"human_decision": {"$ne": None}, "routing_decision": "HUMAN_REVIEW"}))
    agreements = 0
    for c in reviewed:
        ai_pred = "Attack" if c["attack_probability"] > 0.5 else "Normal"
        if ai_pred == c["human_decision"]:
            agreements += 1

    agreement_rate = agreements / len(reviewed) if reviewed else 0.0

    return {
        "total_cases": total_cases,
        "auto_cleared": auto_cleared,
        "auto_escalated": auto_escalated,
        "human_review": human_review,
        "automation_rate": automation_rate,
        "human_review_rate": human_rate,
        "ai_human_agreement_rate": agreement_rate,
        "note": "AI-human agreement is computed ONLY over human-reviewed cases. Auto-cleared/escalated cases are never human-verified.",
    }


@app.get("/model-performance")
def get_model_performance(user: str = Depends(get_current_user)):
    metrics = list(db.model_metrics.find({}, {"_id": 0}))
    return {"metrics": sanitize_json_value(metrics)}


@app.get("/evaluation-artifacts")
def get_evaluation_artifacts(user: str = Depends(get_current_user)):
    """Return saved offline experiment artifacts (never fabricated)."""
    def _load_json(path: str) -> Any:
        if os.path.exists(path):
            with open(path, "r") as f:
                return json.load(f)
        return None

    return sanitize_json_value({
        "dataset_summary": _load_json(os.path.join(UNSW_DIR, "dataset_summary.json")),
        "experiments": _load_json(os.path.join(UNSW_DIR, "experiments.json")),
        "calibration": _load_json(os.path.join(UNSW_DIR, "calibration_results.json")),
        "routing": _load_json(os.path.join(UNSW_DIR, "routing_eval.json")),
        "rag": _load_json(os.path.join(ROOT_DIR, "artifacts", "rag_eval.json")),
        "demo_metrics": _load_json(os.path.join(ROOT_DIR, "metrics.json")),
    })


@app.get("/settings")
def get_settings(
    dataset: Literal["unsw_nb15", "demo"] = Query("unsw_nb15"),
    user: str = Depends(get_current_user),
):
    low_t, high_t = _get_thresholds(dataset)
    unsw_low, unsw_high = _get_thresholds("unsw_nb15")
    demo_low, demo_high = _get_thresholds("demo")
    return sanitize_json_value({
        "dataset": dataset,
        "low_threshold": low_t,
        "high_threshold": high_t,
        "thresholds": {
            "unsw_nb15": {"low_threshold": unsw_low, "high_threshold": unsw_high},
            "demo": {"low_threshold": demo_low, "high_threshold": demo_high},
        },
    })


@app.put("/settings")
def update_settings(settings: dict = Body(...), user: str = Depends(get_current_user)):
    dataset = settings.get("dataset", "unsw_nb15")
    if dataset not in ("unsw_nb15", "demo"):
        raise HTTPException(status_code=400, detail="dataset must be 'unsw_nb15' or 'demo'.")
    if "low_threshold" not in settings or "high_threshold" not in settings:
        raise HTTPException(status_code=400, detail="Both low_threshold and high_threshold are required.")
    try:
        low_t = float(settings["low_threshold"])
        high_t = float(settings["high_threshold"])
    except (TypeError, ValueError):
        raise HTTPException(status_code=400, detail="Thresholds must be numeric.")
    if not (0.0 <= low_t < high_t <= 1.0):
        raise HTTPException(status_code=400, detail="Thresholds must satisfy 0 <= low_threshold < high_threshold <= 1.")

    db.settings.update_one(
        {"dataset": dataset},
        {"$set": {"dataset": dataset, "low_threshold": low_t, "high_threshold": high_t}},
        upsert=True,
    )
    return {"status": "success", "dataset": dataset, "low_threshold": low_t, "high_threshold": high_t}


@app.get("/case-history")
def get_case_history(
    page: int = 1,
    limit: int = 50,
    routing: Optional[str] = None,
    decision: Optional[str] = None,
    user: str = Depends(get_current_user),
):
    query: Dict[str, Any] = {}
    if routing and routing != "ALL":
        query["routing_decision"] = routing
    if decision and decision != "ALL":
        if decision == "Pending":
            query["human_decision"] = None
            query["routing_decision"] = "HUMAN_REVIEW"
        else:
            query["human_decision"] = decision

    skip = max(page - 1, 0) * limit
    cases = [
        sanitize_json_value(c)
        for c in db.cases.find(query, {"_id": 0}).sort("created_at", -1).skip(skip).limit(limit)
    ]
    total = db.cases.count_documents(query)
    return {
        "data": cases,
        "total": total,
        "page": page,
        "limit": limit,
    }


@app.get("/case/{case_id}")
def get_case_detail(case_id: str, user: str = Depends(get_current_user)):
    case = db.cases.find_one({"case_id": case_id}, {"_id": 0})
    if not case:
        raise HTTPException(status_code=404, detail="Case not found")
    return sanitize_json_value(case)


@app.delete("/case/{case_id}")
def delete_case(case_id: str, user: str = Depends(get_current_user)):
    res = db.cases.delete_one({"case_id": case_id})
    if res.deleted_count == 0:
        raise HTTPException(status_code=404, detail="Case not found")
    return {"status": "success"}
