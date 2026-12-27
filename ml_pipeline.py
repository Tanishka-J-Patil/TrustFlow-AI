import datetime
import json
import os
import sys

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from dotenv import load_dotenv
from pymongo import MongoClient
from sklearn.ensemble import RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from trustflow.preprocessing import DEMO_NUMERIC_COLS as NUMERIC_COLS, preprocess_demo_df
from trustflow.routing import apply_calibrator_probs, select_thresholds_or_human_review

load_dotenv()

# Configuration
DATA_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "trustflow_cybersecurity_event_dataset_2000_full.csv")
NUMERIC_COLS = [
    "network_bytes", "connection_duration_sec", "failed_login_count",
    "payload_size_kb", "reputation_score", "connection_frequency"
]

def load_and_deduplicate(filepath):
    print(f"Loading data from {filepath}...")
    df = pd.read_csv(filepath)
    initial_count = len(df)
    df.drop_duplicates(inplace=True)
    df.drop_duplicates(subset=['event_id'], keep='first', inplace=True)
    final_count = len(df)
    print(f"Removed {initial_count - final_count} duplicate rows.")
    return df

def preprocess_features(df):
    df_processed = df.copy()
    event_ids = df_processed['event_id']
    X = df_processed.drop(['event_id', 'attack_label'], axis=1)
    y = df_processed['attack_label']
    return X, y, event_ids

def calculate_iqr_bounds(series):
    Q1 = series.quantile(0.25)
    Q3 = series.quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    return lower_bound, upper_bound

def run_pipeline():
    df = load_and_deduplicate(DATA_FILE)

    X, y, event_ids = preprocess_features(df)

    total = len(X)
    print(f"Total rows after deduplication: {total}")

    # Stratified split: Train (70%), Val (15%), Test (15%)
    X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.30, stratify=y, random_state=42)
    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=42)

    print(f"Dataset split raw counts -> Train: {len(X_train)} | Validation: {len(X_val)} | Test: {len(X_test)}")

    # Fit Imputation and Outlier logic on TRAIN
    imputation_values = {}
    outlier_bounds = {}

    for col in NUMERIC_COLS:
        imputation_values[col] = float(X_train[col].median())
        lower, upper = calculate_iqr_bounds(X_train[col])
        outlier_bounds[col] = [float(lower), float(upper)]

    X_train_rf = preprocess_demo_df(X_train, imputation_values, outlier_bounds, for_rf=True)
    expected_cols = list(X_train_rf.columns)
    X_val_rf = preprocess_demo_df(X_val, imputation_values, outlier_bounds, for_rf=True, expected_columns=expected_cols)
    X_test_rf = preprocess_demo_df(X_test, imputation_values, outlier_bounds, for_rf=True, expected_columns=expected_cols)

    X_train_xgb = preprocess_demo_df(X_train, imputation_values, outlier_bounds, for_rf=False, expected_columns=expected_cols)
    X_val_xgb = preprocess_demo_df(X_val, imputation_values, outlier_bounds, for_rf=False, expected_columns=expected_cols)
    X_test_xgb = preprocess_demo_df(X_test, imputation_values, outlier_bounds, for_rf=False, expected_columns=expected_cols)

    # ---------------------------------------------------------
    # Evaluation Helper
    # ---------------------------------------------------------
    def evaluate_model(model, X_t, y_t, name):
        preds = model.predict(X_t)
        probs = model.predict_proba(X_t)[:, 1]
        metrics = {
            "model_name": name,
            "accuracy": float(accuracy_score(y_t, preds)),
            "precision": float(precision_score(y_t, preds, pos_label=1)),
            "recall": float(recall_score(y_t, preds, pos_label=1)),
            "f1_score": float(f1_score(y_t, preds, pos_label=1)),
            "roc_auc": float(roc_auc_score(y_t, probs)),
            "confusion_matrix": confusion_matrix(y_t, preds).tolist()
        }
        return metrics, probs

    # ---------------------------------------------------------
    # ISSUE 2/3: Before / After Class Balancing Comparison
    # ---------------------------------------------------------
    print("\n--- RUNNING MODELS WITHOUT CLASS BALANCING ---")
    xgb_unbalanced = xgb.XGBClassifier(scale_pos_weight=1, random_state=42, eval_metric='logloss')
    xgb_unbalanced.fit(X_train_xgb, y_train)
    rf_unbalanced = RandomForestClassifier(class_weight=None, random_state=42)
    rf_unbalanced.fit(X_train_rf, y_train)

    xgb_unbal_metrics, _ = evaluate_model(xgb_unbalanced, X_test_xgb, y_test, "XGBoost (Unbalanced)")
    rf_unbal_metrics, _ = evaluate_model(rf_unbalanced, X_test_rf, y_test, "Random Forest (Unbalanced)")

    print("XGBoost (Unbalanced) Metrics:", xgb_unbal_metrics)
    print("RF (Unbalanced) Metrics:", rf_unbal_metrics)

    print("\n--- RUNNING MODELS WITH CLASS BALANCING ---")
    count_normal = (y_train == 0).sum()
    count_attack = (y_train == 1).sum()
    scale_pos_weight = count_normal / count_attack
    print(f"XGBoost Computed scale_pos_weight: {scale_pos_weight:.2f}")

    xgb_model = xgb.XGBClassifier(scale_pos_weight=scale_pos_weight, random_state=42, eval_metric='logloss')
    xgb_model.fit(X_train_xgb, y_train)

    rf_model = RandomForestClassifier(class_weight='balanced', random_state=42)
    rf_model.fit(X_train_rf, y_train)

    xgb_metrics, xgb_test_probs = evaluate_model(xgb_model, X_test_xgb, y_test, "XGBoost (Balanced)")
    rf_metrics, rf_test_probs = evaluate_model(rf_model, X_test_rf, y_test, "Random Forest (Balanced)")

    print("XGBoost (Balanced) Metrics:", xgb_metrics)
    print("RF (Balanced) Metrics:", rf_metrics)

    best_model_name = "XGBoost" if xgb_metrics["f1_score"] > rf_metrics["f1_score"] else "Random Forest"
    best_model = xgb_model if best_model_name == "XGBoost" else rf_model
    best_metrics = xgb_metrics if best_model_name == "XGBoost" else rf_metrics
    print(f"Selected Best Model: {best_model_name}")

    # Validation calibration (Raw vs Platt vs Isotonic on Val ONLY)
    val_raw_probs = np.clip(best_model.predict_proba(X_val_xgb if best_model_name == "XGBoost" else X_val_rf)[:, 1], 1e-7, 1.0 - 1e-7)
    val_logits = np.log(val_raw_probs / (1.0 - val_raw_probs)).reshape(-1, 1)
    platt_cal = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000, random_state=42)
    platt_cal.fit(val_logits, y_val)
    iso_cal = IsotonicRegression(out_of_bounds="clip")
    iso_cal.fit(val_raw_probs, y_val)

    cal_candidates = [
        ("raw", None, brier_score_loss(y_val, val_raw_probs)),
        ("platt", platt_cal, brier_score_loss(y_val, apply_calibrator_probs(val_raw_probs, platt_cal, "platt"))),
        ("isotonic", iso_cal, brier_score_loss(y_val, apply_calibrator_probs(val_raw_probs, iso_cal, "isotonic"))),
    ]
    demo_cal_method, demo_cal_obj, demo_val_brier = min(cal_candidates, key=lambda x: x[2])
    print(f"Demo validation calibrator: {demo_cal_method} (Val Brier={demo_val_brier:.4f})")

    # Threshold sweep on Validation Set (using calibrated probabilities)
    val_probs = apply_calibrator_probs(val_raw_probs, demo_cal_obj, method=demo_cal_method)

    # We want to find LOW and HIGH thresholds.
    # Try combinations of thresholds
    low_candidates = np.arange(0.1, 0.4, 0.05)
    high_candidates = np.arange(0.6, 0.95, 0.05)

    sweep_results = []

    for l_t in low_candidates:
        for h_t in high_candidates:
            if l_t >= h_t: continue

            auto_cleared = (val_probs < l_t)
            auto_escalated = (val_probs > h_t)
            human_review = ~(auto_cleared | auto_escalated)

            auto_cleared_correct = ((val_probs < l_t) & (y_val == 0)).sum()
            auto_escalated_correct = ((val_probs > h_t) & (y_val == 1)).sum()

            total_auto = auto_cleared.sum() + auto_escalated.sum()
            total_cases = len(val_probs)

            automation_rate = total_auto / total_cases if total_cases > 0 else 0

            errors_in_auto = total_auto - (auto_cleared_correct + auto_escalated_correct)
            error_rate = errors_in_auto / total_auto if total_auto > 0 else 0

            sweep_results.append({
                "low_threshold": float(l_t),
                "high_threshold": float(h_t),
                "automation_rate": float(automation_rate),
                "error_rate": float(error_rate)
            })

    # Pick thresholds meeting <= 2% error cap; otherwise route everything to HUMAN_REVIEW (0.0, 1.0)
    low_t, high_t, best_threshold, met_cap = select_thresholds_or_human_review(
        sweep_results, max_error_rate=0.02
    )
    print(f"Selected Thresholds (met_cap={met_cap}):", best_threshold)

    # Feature importances
    if best_model_name == "XGBoost":
        importance_dict = best_model.get_booster().get_score(importance_type='weight')
        # Normalize
        total = sum(importance_dict.values())
        feat_importances = {k: v/total for k, v in importance_dict.items()}
    else:
        importances = best_model.feature_importances_
        feat_importances = {X_train_rf.columns[i]: float(importances[i]) for i in range(len(importances))}

    best_metrics["feature_importances"] = feat_importances
    best_metrics["evaluated_at"] = datetime.datetime.now(datetime.timezone.utc).isoformat().replace("+00:00", "Z")

    # Save models and artifacts
    base_dir = os.path.dirname(os.path.abspath(__file__))
    joblib.dump(xgb_model, os.path.join(base_dir, "xgb_model.joblib"))
    joblib.dump(rf_model, os.path.join(base_dir, "rf_model.joblib"))
    joblib.dump({"method": demo_cal_method, "calibrator": demo_cal_obj}, os.path.join(base_dir, "calibrator_demo.joblib"))

    with open(os.path.join(base_dir, "preprocessing_params.json"), "w") as f:
        json.dump({
            "imputation_values": imputation_values,
            "outlier_bounds": outlier_bounds,
            "best_model_name": best_model_name,
            "calibrator_method": demo_cal_method,
            "expected_columns": expected_cols,
            "low_threshold": low_t,
            "high_threshold": high_t,
            "met_error_target": met_cap,
        }, f)

    with open(os.path.join(base_dir, "metrics.json"), "w") as f:
        json.dump({
            "xgb": xgb_metrics,
            "rf": rf_metrics,
            "xgb_unbalanced": xgb_unbal_metrics,
            "rf_unbalanced": rf_unbal_metrics,
            "sweep_results": sweep_results,
            "selected_thresholds": best_threshold,
            "met_error_target": met_cap,
        }, f)

    print("Models and metrics saved locally.")

    # Write to MongoDB if available
    mongo_uri = os.getenv("MONGO_URI")
    if mongo_uri:
        try:
            client = MongoClient(mongo_uri)
            db = client.trustflow
            db.model_metrics.insert_one(dict(xgb_metrics))
            db.model_metrics.insert_one(dict(rf_metrics))

            db.settings.update_one(
                {"dataset": "demo"},
                {"$set": {
                    "dataset": "demo",
                    "low_threshold": low_t,
                    "high_threshold": high_t,
                }},
                upsert=True,
            )
            client.close()
            print("Metrics written to MongoDB.")
        except Exception as e:
            print("Failed to write to MongoDB:", e)

if __name__ == "__main__":
    run_pipeline()
