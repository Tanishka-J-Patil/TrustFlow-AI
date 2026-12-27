from __future__ import annotations

import datetime
import io
import json
import os
import sys
import uuid
from typing import Any, Dict, List, Optional

import joblib
import jwt
import pandas as pd
from dotenv import load_dotenv
from fastapi import Body, Depends, FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import OAuth2PasswordBearer, OAuth2PasswordRequestForm
from passlib.context import CryptContext
from pydantic import BaseModel
from pymongo import MongoClient
from typing import Literal

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from trustflow.preprocessing import transform_unsw_df
from trustflow.rag import (
    RAGEngine,
    check_explanation_grounding,
    generate_grounded_explanation,
    load_embedding_model,
    sanitize_json_value,
)
from trustflow.routing import apply_calibrator_probs, route_probability
from trustflow.schemas import (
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

SECRET_KEY = os.getenv("JWT_SECRET", "").strip()
if len(SECRET_KEY.encode("utf-8")) < 32:
    raise RuntimeError("JWT_SECRET environment variable must be set and at least 32 bytes long.")
ALGORITHM = "HS256"
MAX_CSV_BYTES = int(os.getenv("MAX_CSV_BYTES", str(2 * 1024 * 1024)))
MAX_CSV_ROWS = int(os.getenv("MAX_CSV_ROWS", "1000"))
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


def get_current_user(token: str = Depends(oauth2_scheme)) -> Dict[str, str]:
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        username: Optional[str] = payload.get("sub")
        if username is None:
            raise HTTPException(status_code=401, detail="Invalid authentication")
    except jwt.PyJWTError:
        raise HTTPException(status_code=401, detail="Invalid authentication")
    user_doc = db.users.find_one({"username": username}, {"_id": 0, "username": 1, "role": 1})
    if not user_doc:
        raise HTTPException(status_code=401, detail="Invalid authentication")
    return {
        "username": user_doc["username"],
        "role": user_doc.get("role", "analyst"),
    }


def require_admin(current_user: Dict[str, str] = Depends(get_current_user)) -> Dict[str, str]:
    if current_user.get("role") != "admin":
        raise HTTPException(status_code=403, detail="Admin role required for this action")
    return current_user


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

# Load UNSW-NB15 ML artifacts
UNSW_DIR = os.path.join(ROOT_DIR, "artifacts", "unsw_nb15")


def _load_unsw_artifacts() -> Dict[str, Any]:
    model_path = os.path.join(UNSW_DIR, "best_reduced_model.joblib")
    prep_path = os.path.join(UNSW_DIR, "preprocessing_reduced.json")
    cal_path = os.path.join(UNSW_DIR, "calibrator.joblib")
    exp_path = os.path.join(UNSW_DIR, "experiments.json")
    route_path = os.path.join(UNSW_DIR, "routing_eval.json")

    if not (os.path.exists(model_path) and os.path.exists(prep_path) and os.path.exists(route_path)):
        raise RuntimeError(
            "UNSW-NB15 artifacts not found. Run scripts/prepare_unsw_nb15.py and scripts/run_experiments.py first."
        )

    with open(prep_path, "r") as f:
        prep_params = json.load(f)
    with open(exp_path, "r") as f:
        exp_meta = json.load(f)
    with open(route_path, "r") as f:
        route_meta = json.load(f)

    cal_bundle = joblib.load(cal_path) if os.path.exists(cal_path) else {"method": "raw", "calibrator": None}

    return {
        "model": joblib.load(model_path),
        "prep_params": prep_params,
        "cal_method": cal_bundle.get("method", "raw"),
        "cal_obj": cal_bundle.get("calibrator"),
        "model_name": exp_meta["best_reduced_model_name"],
        "needs_scaling": bool(exp_meta.get("best_reduced_needs_scaling", False)),
        "feature_importances": exp_meta.get("best_reduced_feature_importances", {}),
        "low_threshold": float(route_meta["selected_low_threshold"]),
        "high_threshold": float(route_meta["selected_high_threshold"]),
        "met_error_target": bool(route_meta.get("met_error_target", False)),
    }


unsw_artifacts = _load_unsw_artifacts()

# Precompute UNSW-NB15 train-only RAG embedding matrix once at startup
rag_shared_model = load_embedding_model("all-MiniLM-L6-v2")
rag_engine = RAGEngine("all-MiniLM-L6-v2", model=rag_shared_model, dataset="unsw_nb15")


def init_rag_engines(target_db: Any = None, force_reseed: bool = False) -> Dict[str, int]:
    """Ensure UNSW-NB15 train-only historical cases are seeded in MongoDB and load RAG matrix."""
    active_db = target_db if target_db is not None else db
    seed_historical_cases(active_db, model=rag_shared_model, force_reseed=force_reseed)
    count = rag_engine.load_from_collection(active_db.historical_cases, dataset="unsw_nb15")
    return {"unsw_nb15": count}


def seed_admin_from_env(target_db: Any = None) -> None:
    admin_user = os.getenv("ADMIN_USERNAME", "").strip()
    admin_pass = os.getenv("ADMIN_PASSWORD", "").strip()
    if admin_user and admin_pass:
        active_db = target_db if target_db is not None else db
        active_db.users.update_one(
            {"username": admin_user},
            {"$set": {
                "username": admin_user,
                "hashed_password": get_password_hash(admin_pass),
                "role": "admin",
            }},
            upsert=True,
        )


try:
    init_rag_engines(db)
    seed_admin_from_env(db)
except Exception:
    pass


def _get_thresholds() -> tuple[float, float]:
    settings = db.settings.find_one({"dataset": "unsw_nb15"})
    if not settings:
        settings = db.settings.find_one({"dataset": {"$exists": False}}) or {}
    low_t = float(settings.get("low_threshold", unsw_artifacts["low_threshold"]))
    high_t = float(settings.get("high_threshold", unsw_artifacts["high_threshold"]))
    return low_t, high_t


def _get_top_features() -> List[Dict[str, Any]]:
    fi = unsw_artifacts.get("feature_importances") or {}
    sorted_fi = sorted(fi.items(), key=lambda x: x[1], reverse=True)[:5]
    return [{"feature": k, "importance": float(v)} for k, v in sorted_fi]


def _predict_batch_and_route(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Shared preprocessing + calibration + routing path for single & CSV batch UNSW-NB15 inference."""
    df_raw = pd.DataFrame(records)
    low_t, high_t = _get_thresholds()

    X_proc = transform_unsw_df(
        df_raw,
        unsw_artifacts["prep_params"],
        scale=unsw_artifacts["needs_scaling"],
    )
    raw_probs = unsw_artifacts["model"].predict_proba(X_proc)[:, 1]
    cal_method = unsw_artifacts["cal_method"]
    cal_probs = apply_calibrator_probs(raw_probs, unsw_artifacts["cal_obj"], method=cal_method)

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
        "dataset": "unsw_nb15",
        "model_used": unsw_artifacts["model_name"],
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
    db.users.insert_one({
        "username": user.username,
        "hashed_password": hashed_pwd,
        "role": "analyst",
    })
    return {"status": "success", "role": "analyst"}


@app.post("/login")
def login(form_data: OAuth2PasswordRequestForm = Depends()):
    user = db.users.find_one({"username": form_data.username})
    if not user or not verify_password(form_data.password, user["hashed_password"]):
        raise HTTPException(status_code=401, detail="Incorrect username or password")

    role = user.get("role", "analyst")
    token = jwt.encode(
        {
            "sub": user["username"],
            "role": role,
            "exp": datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(hours=24),
        },
        SECRET_KEY,
        algorithm=ALGORITHM,
    )
    return {
        "access_token": token,
        "token_type": "bearer",
        "username": user["username"],
        "role": role,
    }


@app.get("/me")
def get_me(current_user: Dict[str, str] = Depends(get_current_user)):
    return current_user


@app.get("/schemas")
def get_schemas(user: Dict[str, str] = Depends(get_current_user)):
    unsw_schema = unsw_artifacts["prep_params"].get("validation_schema", {})
    return sanitize_json_value({
        "dataset": "unsw_nb15",
        "columns": get_required_columns("unsw_nb15"),
        "fields": unsw_schema,
        "example": {k: v.get("example", 0) for k, v in unsw_schema.items()},
    })


def _evaluate_live_grounding(
    explanation: str,
    explanation_status: str,
    similar_cases: List[Dict[str, Any]],
) -> tuple[Optional[bool], Optional[Dict[str, Any]]]:
    if explanation_status != "available":
        return None, None
    report = check_explanation_grounding(explanation, similar_cases)
    return bool(report["is_grounded"]), report


def _create_single_case(record: Dict[str, Any]) -> Dict[str, Any]:
    batch_out = _predict_batch_and_route([record])
    item = batch_out["items"][0]

    if rag_engine.embedding_matrix is None:
        try:
            init_rag_engines(db)
        except Exception:
            pass

    similar_cases, relevance = rag_engine.retrieve(record, top_k=5)
    explanation, explanation_status = generate_grounded_explanation(
        prediction=item["predicted_label"],
        evidence=similar_cases,
        query_features=record,
        attack_probability=item["attack_probability"],
    )
    explanation_grounded, grounding_check = _evaluate_live_grounding(
        explanation, explanation_status, similar_cases
    )

    top_features = _get_top_features()
    case_id = f"CASE_{uuid.uuid4().hex[:8].upper()}"

    result = {
        "case_id": case_id,
        "dataset": "unsw_nb15",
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
        "explanation_grounded": explanation_grounded,
        "grounding_check": grounding_check,
        "human_decision": None,
        "reviewed_by": None,
        "created_at": _utc_now_iso(),
        "reviewed_at": None,
    }

    db.cases.insert_one(result)
    result.pop("_id", None)
    return sanitize_json_value(result)


@app.post("/predict")
@app.post("/predict-unsw")
def predict_event(data: UNSWReducedFeatures, user: Dict[str, str] = Depends(get_current_user)):
    return _create_single_case(data.model_dump())


@app.post("/predict-csv")
async def predict_csv(
    file: UploadFile = File(...),
    persist: bool = Query(True),
    user: Dict[str, str] = Depends(get_current_user),
):
    raw_bytes = await file.read(MAX_CSV_BYTES + 1)
    if len(raw_bytes) > MAX_CSV_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"CSV file exceeds maximum allowed size of {MAX_CSV_BYTES} bytes.",
        )
    if not raw_bytes or not raw_bytes.strip():
        raise HTTPException(status_code=400, detail="Uploaded CSV file is empty.")

    try:
        df = pd.read_csv(io.BytesIO(raw_bytes))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not parse CSV file: {str(exc)}")

    if df.empty:
        raise HTTPException(status_code=400, detail="Uploaded CSV contains headers but zero data rows.")
    if len(df) > MAX_CSV_ROWS:
        raise HTTPException(
            status_code=400,
            detail=f"CSV contains {len(df)} rows, exceeding the maximum allowed {MAX_CSV_ROWS} rows.",
        )

    try:
        valid_indices, valid_records, row_errors = validate_csv_dataframe(df, dataset="unsw_nb15")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    error_map = {e["row_index"]: e["errors"] for e in row_errors}

    batch_out = _predict_batch_and_route(valid_records) if valid_records else None

    valid_map: Dict[int, Dict[str, Any]] = {}
    if batch_out:
        top_features = _get_top_features()
        for row_idx, item in zip(valid_indices, batch_out["items"]):
            case_id = f"CASE_{uuid.uuid4().hex[:8].upper()}"
            row_res = {
                "row_index": row_idx,
                "status": "ok",
                "case_id": case_id,
                "dataset": "unsw_nb15",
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
                    "persisted": True,
                    "low_threshold": batch_out["low_threshold"],
                    "high_threshold": batch_out["high_threshold"],
                    "model_used": batch_out["model_used"],
                    "top_contributing_features": top_features,
                    "similar_cases": [],
                    "evidence_relevance": 0.0,
                    "explanation": None,
                    "explanation_status": "not_generated",
                    "explanation_grounded": None,
                    "grounding_check": None,
                    "human_decision": None,
                    "reviewed_by": None,
                    "created_at": _utc_now_iso(),
                    "reviewed_at": None,
                }
                db.cases.insert_one(db_doc)
            row_res["persisted"] = bool(persist)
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

    low_t, high_t = _get_thresholds()
    return sanitize_json_value({
        "dataset": "unsw_nb15",
        "persisted": bool(persist),
        "model_used": unsw_artifacts["model_name"],
        "calibrator_used": unsw_artifacts["cal_method"],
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
def get_review_queue(user: Dict[str, str] = Depends(get_current_user)):
    cases = list(db.cases.find({"routing_decision": "HUMAN_REVIEW", "human_decision": None}).sort("created_at", -1))
    sanitized = []
    for c in cases:
        c.pop("_id", None)
        sanitized.append(sanitize_json_value(c))
    return sanitized


@app.post("/human-decision")
def submit_human_decision(req: HumanDecisionRequest, user: Dict[str, str] = Depends(get_current_user)):
    now_iso = _utc_now_iso()
    res = db.cases.update_one(
        {"case_id": req.case_id, "human_decision": None},
        {"$set": {
            "human_decision": req.human_decision,
            "reviewed_by": user["username"],
            "reviewed_at": now_iso,
        }},
    )
    if res.matched_count == 0:
        existing = db.cases.find_one({"case_id": req.case_id}, {"_id": 0, "human_decision": 1, "reviewed_by": 1})
        if not existing:
            raise HTTPException(status_code=404, detail="Case not found")
        reviewer = existing.get("reviewed_by") or "an analyst"
        raise HTTPException(
            status_code=409,
            detail=f"Case has already been reviewed ({existing['human_decision']}) by {reviewer}. Repeat reviews are blocked.",
        )
    return {"status": "success", "reviewed_by": user["username"], "reviewed_at": now_iso}


@app.get("/metrics")
def get_metrics(user: Dict[str, str] = Depends(get_current_user)):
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


@app.get("/evaluation-artifacts")
def get_evaluation_artifacts(user: Dict[str, str] = Depends(get_current_user)):
    """Return saved offline UNSW-NB15 experiment artifacts (never fabricated)."""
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
    })


@app.get("/settings")
def get_settings(user: Dict[str, str] = Depends(get_current_user)):
    low_t, high_t = _get_thresholds()
    return sanitize_json_value({
        "dataset": "unsw_nb15",
        "low_threshold": low_t,
        "high_threshold": high_t,
        "recommended_low_threshold": unsw_artifacts["low_threshold"],
        "recommended_high_threshold": unsw_artifacts["high_threshold"],
        "met_error_target": unsw_artifacts["met_error_target"],
    })


@app.put("/settings")
def update_settings(settings: dict = Body(...), user: Dict[str, str] = Depends(require_admin)):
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
        {"dataset": "unsw_nb15"},
        {"$set": {"dataset": "unsw_nb15", "low_threshold": low_t, "high_threshold": high_t}},
        upsert=True,
    )
    return {"status": "success", "dataset": "unsw_nb15", "low_threshold": low_t, "high_threshold": high_t}


@app.get("/case-history")
def get_case_history(
    page: int = 1,
    limit: int = 50,
    routing: Optional[str] = None,
    decision: Optional[str] = None,
    user: Dict[str, str] = Depends(get_current_user),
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
def get_case_detail(case_id: str, user: Dict[str, str] = Depends(get_current_user)):
    case = db.cases.find_one({"case_id": case_id}, {"_id": 0})
    if not case:
        raise HTTPException(status_code=404, detail="Case not found")
    return sanitize_json_value(case)


@app.post("/case/{case_id}/explain")
def generate_case_explanation(case_id: str, user: Dict[str, str] = Depends(get_current_user)):
    case = db.cases.find_one({"case_id": case_id}, {"_id": 0})
    if not case:
        raise HTTPException(status_code=404, detail="Case not found")

    if rag_engine.embedding_matrix is None:
        try:
            init_rag_engines(db)
        except Exception:
            pass

    record = case.get("input_data") or {}
    pred_label = case.get("predicted_label")
    if not pred_label:
        _, pred_label = route_probability(
            float(case.get("attack_probability", 0.5)),
            float(case.get("low_threshold", unsw_artifacts["low_threshold"])),
            float(case.get("high_threshold", unsw_artifacts["high_threshold"])),
        )

    similar_cases, relevance = rag_engine.retrieve(record, top_k=5)
    explanation, explanation_status = generate_grounded_explanation(
        prediction=pred_label,
        evidence=similar_cases,
        query_features=record,
        attack_probability=case.get("attack_probability"),
    )
    explanation_grounded, grounding_check = _evaluate_live_grounding(
        explanation, explanation_status, similar_cases
    )

    update_fields = {
        "similar_cases": similar_cases,
        "evidence_relevance": relevance,
        "explanation": explanation,
        "explanation_status": explanation_status,
        "explanation_grounded": explanation_grounded,
        "grounding_check": grounding_check,
        "explanation_generated_at": _utc_now_iso(),
    }
    db.cases.update_one({"case_id": case_id}, {"$set": update_fields})
    updated = db.cases.find_one({"case_id": case_id}, {"_id": 0})
    return sanitize_json_value(updated)


@app.delete("/case/{case_id}")
def delete_case(case_id: str, user: Dict[str, str] = Depends(require_admin)):
    res = db.cases.delete_one({"case_id": case_id})
    if res.deleted_count == 0:
        raise HTTPException(status_code=404, detail="Case not found")
    return {"status": "success"}
