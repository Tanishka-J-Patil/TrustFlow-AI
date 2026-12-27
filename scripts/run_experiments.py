"""Phases 2, 3, and 4 reproducible experiment runner on UNSW-NB15 splits.

- Phase 2: Logistic Regression vs Random Forest vs XGBoost (balanced & unbalanced),
  hyperparameter tuning on TRAIN/VAL only, feature ablation (full vs reduced vs dropped group),
  single final evaluation on TEST.
- Phase 3: Probability calibration (Raw vs Platt vs Isotonic) fit on VALIDATION only,
  reporting ECE, Brier score, and reliability diagram bins.
- Phase 4: Confidence routing threshold sweep on VALIDATION calibrated probabilities,
  coverage-vs-risk trade-off, and single final evaluation on TEST.
"""

from __future__ import annotations

import json
import os
import sys
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from trustflow.preprocessing import fit_unsw_preprocessor, transform_unsw_df
from trustflow.routing import apply_calibrator_probs, select_thresholds_or_human_review

SPLIT_DIR = os.path.join(ROOT_DIR, "data", "unsw_nb15", "splits")
ARTIFACT_DIR = os.path.join(ROOT_DIR, "artifacts", "unsw_nb15")
SEED = 42


def compute_classification_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, Any]:
    preds = (probs >= threshold).astype(int)
    return {
        "accuracy": float(accuracy_score(y_true, preds)),
        "precision": float(precision_score(y_true, preds, zero_division=0)),
        "recall": float(recall_score(y_true, preds, zero_division=0)),
        "f1": float(f1_score(y_true, preds, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probs)),
        "pr_auc": float(average_precision_score(y_true, probs)),
        "confusion_matrix": confusion_matrix(y_true, preds).tolist(),
    }


def compute_pr_curve_points(y_true: np.ndarray, probs: np.ndarray, max_points: int = 50) -> List[Dict[str, float]]:
    precision, recall, _ = precision_recall_curve(y_true, probs)
    n = len(precision)
    if n <= max_points:
        idxs = np.arange(n)
    else:
        idxs = np.unique(np.linspace(0, n - 1, max_points, dtype=int))
    return [
        {"recall": float(recall[i]), "precision": float(precision[i])}
        for i in idxs
    ]


def compute_ece_and_reliability(
    y_true: np.ndarray,
    probs: np.ndarray,
    n_bins: int = 10,
) -> Tuple[float, List[Dict[str, Any]]]:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n_total = len(y_true)
    bin_rows: List[Dict[str, Any]] = []

    for i in range(n_bins):
        lo, hi = float(bins[i]), float(bins[i + 1])
        if i == n_bins - 1:
            mask = (probs >= lo) & (probs <= hi)
        else:
            mask = (probs >= lo) & (probs < hi)
        count = int(mask.sum())
        if count > 0:
            mean_pred = float(probs[mask].mean())
            frac_pos = float(y_true[mask].mean())
            ece += (count / n_total) * abs(frac_pos - mean_pred)
        else:
            mean_pred = None
            frac_pos = None
        bin_rows.append({
            "bin_lower": round(lo, 2),
            "bin_upper": round(hi, 2),
            "bin_center": round((lo + hi) / 2.0, 3),
            "count": count,
            "mean_predicted_prob": mean_pred,
            "fraction_positives": frac_pos,
        })
    return float(ece), bin_rows


def evaluate_routing_grid(
    y_true: np.ndarray,
    probs: np.ndarray,
    low_candidates: np.ndarray,
    high_candidates: np.ndarray,
) -> List[Dict[str, Any]]:
    results = []
    n_total = len(y_true)
    for l_t in low_candidates:
        for h_t in high_candidates:
            if l_t >= h_t:
                continue
            clear_mask = probs < l_t
            esc_mask = probs > h_t
            rev_mask = ~(clear_mask | esc_mask)

            n_clear = int(clear_mask.sum())
            n_esc = int(esc_mask.sum())
            n_rev = int(rev_mask.sum())
            n_auto = n_clear + n_esc

            false_clear = int((clear_mask & (y_true == 1)).sum())
            false_esc = int((esc_mask & (y_true == 0)).sum())
            total_auto_err = false_clear + false_esc

            automation_rate = float(n_auto / n_total) if n_total else 0.0
            human_review_rate = float(n_rev / n_total) if n_total else 0.0
            auto_error_rate = float(total_auto_err / n_auto) if n_auto > 0 else 0.0
            false_clear_rate_auto = float(false_clear / n_clear) if n_clear > 0 else 0.0
            false_esc_rate_auto = float(false_esc / n_esc) if n_esc > 0 else 0.0

            results.append({
                "low_threshold": round(float(l_t), 4),
                "high_threshold": round(float(h_t), 4),
                "n_total": n_total,
                "n_auto_clear": n_clear,
                "n_auto_escalate": n_esc,
                "n_human_review": n_rev,
                "false_clears": false_clear,
                "false_escalates": false_esc,
                "automation_rate": automation_rate,
                "human_review_rate": human_review_rate,
                "automated_error_rate": auto_error_rate,
                "false_clear_rate_among_cleared": false_clear_rate_auto,
                "false_escalate_rate_among_escalated": false_esc_rate_auto,
                "false_clear_rate_overall": float(false_clear / n_total),
                "false_escalate_rate_overall": float(false_esc / n_total),
            })
    return results


def evaluate_single_threshold(
    y_true: np.ndarray,
    probs: np.ndarray,
    low_t: float,
    high_t: float,
) -> Dict[str, Any]:
    return evaluate_routing_grid(y_true, probs, np.array([low_t]), np.array([high_t]))[0]


def tune_and_train_models(
    X_train_df: pd.DataFrame,
    y_train: np.ndarray,
    X_val_df: pd.DataFrame,
    y_val: np.ndarray,
    prep_params: Dict[str, Any],
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Train LR, RF, and XGBoost (balanced & unbalanced), tuned on Val F1."""
    X_tr_scaled = transform_unsw_df(X_train_df, prep_params, scale=True)
    X_va_scaled = transform_unsw_df(X_val_df, prep_params, scale=True)
    X_tr_raw = transform_unsw_df(X_train_df, prep_params, scale=False)
    X_va_raw = transform_unsw_df(X_val_df, prep_params, scale=False)

    neg = int((y_train == 0).sum())
    pos = int((y_train == 1).sum())
    pos_weight = float(neg / pos)

    records = []
    fitted = {}

    # 1. Logistic Regression (Unbalanced & Balanced)
    for balanced in (False, True):
        cw = "balanced" if balanced else None
        best_c, best_val_f1, best_lr = None, -1.0, None
        for c_val in (0.01, 0.1, 1.0, 10.0):
            clf = LogisticRegression(
                C=c_val, class_weight=cw, max_iter=1000, random_state=SEED
            )
            clf.fit(X_tr_scaled, y_train)
            val_p = clf.predict_proba(X_va_scaled)[:, 1]
            vf1 = f1_score(y_val, (val_p >= 0.5).astype(int), zero_division=0)
            if vf1 > best_val_f1:
                best_val_f1 = vf1
                best_c = c_val
                best_lr = clf
        val_p = best_lr.predict_proba(X_va_scaled)[:, 1]
        key = f"lr_{'balanced' if balanced else 'unbalanced'}"
        records.append({
            "key": key,
            "model_family": "Logistic Regression",
            "balanced": balanced,
            "best_params": {"C": best_c, "class_weight": cw},
            "val_metrics": compute_classification_metrics(y_val, val_p),
            "needs_scaling": True,
        })
        fitted[key] = best_lr

    # 2. Random Forest (Unbalanced & Balanced)
    for balanced in (False, True):
        cw = "balanced" if balanced else None
        best_cfg, best_val_f1, best_rf = None, -1.0, None
        for md in (12, 20, None):
            for msl in (1, 3):
                clf = RandomForestClassifier(
                    n_estimators=200,
                    max_depth=md,
                    min_samples_leaf=msl,
                    class_weight=cw,
                    random_state=SEED,
                    n_jobs=-1,
                )
                clf.fit(X_tr_raw, y_train)
                val_p = clf.predict_proba(X_va_raw)[:, 1]
                vf1 = f1_score(y_val, (val_p >= 0.5).astype(int), zero_division=0)
                if vf1 > best_val_f1:
                    best_val_f1 = vf1
                    best_cfg = {"n_estimators": 200, "max_depth": md, "min_samples_leaf": msl, "class_weight": cw}
                    best_rf = clf
        val_p = best_rf.predict_proba(X_va_raw)[:, 1]
        key = f"rf_{'balanced' if balanced else 'unbalanced'}"
        records.append({
            "key": key,
            "model_family": "Random Forest",
            "balanced": balanced,
            "best_params": best_cfg,
            "val_metrics": compute_classification_metrics(y_val, val_p),
            "needs_scaling": False,
        })
        fitted[key] = best_rf

    # 3. XGBoost (Unbalanced & Balanced)
    for balanced in (False, True):
        spw = pos_weight if balanced else 1.0
        best_cfg, best_val_f1, best_xgb = None, -1.0, None
        for md in (4, 6, 8):
            for lr in (0.05, 0.1):
                clf = xgb.XGBClassifier(
                    n_estimators=200,
                    max_depth=md,
                    learning_rate=lr,
                    scale_pos_weight=spw,
                    subsample=0.9,
                    colsample_bytree=0.9,
                    random_state=SEED,
                    eval_metric="logloss",
                    n_jobs=-1,
                )
                clf.fit(X_tr_raw, y_train)
                val_p = clf.predict_proba(X_va_raw)[:, 1]
                vf1 = f1_score(y_val, (val_p >= 0.5).astype(int), zero_division=0)
                if vf1 > best_val_f1:
                    best_val_f1 = vf1
                    best_cfg = {"n_estimators": 200, "max_depth": md, "learning_rate": lr, "scale_pos_weight": round(spw, 4)}
                    best_xgb = clf
        val_p = best_xgb.predict_proba(X_va_raw)[:, 1]
        key = f"xgb_{'balanced' if balanced else 'unbalanced'}"
        records.append({
            "key": key,
            "model_family": "XGBoost",
            "balanced": balanced,
            "best_params": best_cfg,
            "val_metrics": compute_classification_metrics(y_val, val_p),
            "needs_scaling": False,
        })
        fitted[key] = best_xgb

    return records, fitted


def main() -> None:
    os.makedirs(ARTIFACT_DIR, exist_ok=True)
    train_df = pd.read_csv(os.path.join(SPLIT_DIR, "train.csv"))
    val_df = pd.read_csv(os.path.join(SPLIT_DIR, "val.csv"))
    test_df = pd.read_csv(os.path.join(SPLIT_DIR, "test.csv"))

    with open(os.path.join(ARTIFACT_DIR, "preprocessing_full.json")) as f:
        full_params = json.load(f)
    with open(os.path.join(ARTIFACT_DIR, "preprocessing_reduced.json")) as f:
        reduced_params = json.load(f)

    y_train = train_df["label"].astype(int).to_numpy()
    y_val = val_df["label"].astype(int).to_numpy()
    y_test = test_df["label"].astype(int).to_numpy()

    reduced_cols = reduced_params["raw_columns"]
    full_cols = full_params["raw_columns"]

    # ---------------------------------------------------------
    # PHASE 2: Model Comparison on Reduced (12-feature) Schema
    # ---------------------------------------------------------
    print("Phase 2A: Training 6 models (LR/RF/XGB x Balanced/Unbalanced) on Reduced 12-feature UNSW-NB15...")
    reduced_records, reduced_fitted = tune_and_train_models(
        train_df[reduced_cols], y_train, val_df[reduced_cols], y_val, reduced_params
    )

    X_te_red_scaled = transform_unsw_df(test_df[reduced_cols], reduced_params, scale=True)
    X_te_red_raw = transform_unsw_df(test_df[reduced_cols], reduced_params, scale=False)

    # Single final evaluation on TEST set
    for rec in reduced_records:
        clf = reduced_fitted[rec["key"]]
        X_te = X_te_red_scaled if rec["needs_scaling"] else X_te_red_raw
        test_p = clf.predict_proba(X_te)[:, 1]
        rec["test_metrics"] = compute_classification_metrics(y_test, test_p)
        rec["test_pr_curve"] = compute_pr_curve_points(y_test, test_p)

    # Pick best reduced model STRICTLY by validation F1
    best_red_rec = max(reduced_records, key=lambda r: r["val_metrics"]["f1"])
    best_red_key = best_red_rec["key"]
    best_red_model = reduced_fitted[best_red_key]
    print(f"Best Reduced model (by Val F1): {best_red_key} | Val F1={best_red_rec['val_metrics']['f1']:.4f} | Test F1={best_red_rec['test_metrics']['f1']:.4f}")

    # ---------------------------------------------------------
    # PHASE 2B: Feature Ablation (Full 42 vs Reduced 12 vs Drop Groups)
    # ---------------------------------------------------------
    print("Phase 2B: Feature ablation study...")
    ablation_results = []

    # 1) Reduced 12 (reference)
    ablation_results.append({
        "ablation": "Reduced (Top-12 TRAIN features)",
        "num_raw_features": len(reduced_cols),
        "val_metrics": best_red_rec["val_metrics"],
        "test_metrics": best_red_rec["test_metrics"],
    })

    # 2) Full 42 features using best model family
    full_records, full_fitted = tune_and_train_models(
        train_df[full_cols], y_train, val_df[full_cols], y_val, full_params
    )
    best_full_rec = max(full_records, key=lambda r: r["val_metrics"]["f1"])
    best_full_clf = full_fitted[best_full_rec["key"]]
    X_te_full = transform_unsw_df(
        test_df[full_cols], full_params, scale=best_full_rec["needs_scaling"]
    )
    full_test_p = best_full_clf.predict_proba(X_te_full)[:, 1]
    ablation_results.append({
        "ablation": f"Full (All {len(full_cols)} raw features, {best_full_rec['key']})",
        "num_raw_features": len(full_cols),
        "val_metrics": best_full_rec["val_metrics"],
        "test_metrics": compute_classification_metrics(y_test, full_test_p),
    })

    # 3) Negative ablation A: Drop TTL & state-TTL group from Reduced (sttl, dttl, ct_state_ttl)
    ttl_drop = {"sttl", "dttl", "ct_state_ttl"}
    red_no_ttl_cols = [c for c in reduced_cols if c not in ttl_drop]
    no_ttl_params = fit_unsw_preprocessor(train_df[red_no_ttl_cols])
    no_ttl_recs, no_ttl_fitted = tune_and_train_models(
        train_df[red_no_ttl_cols], y_train, val_df[red_no_ttl_cols], y_val, no_ttl_params
    )
    best_no_ttl = max(no_ttl_recs, key=lambda r: r["val_metrics"]["f1"])
    X_te_no_ttl = transform_unsw_df(
        test_df[red_no_ttl_cols], no_ttl_params, scale=best_no_ttl["needs_scaling"]
    )
    no_ttl_test_p = no_ttl_fitted[best_no_ttl["key"]].predict_proba(X_te_no_ttl)[:, 1]
    ablation_results.append({
        "ablation": f"Reduced minus TTL group (-sttl,-dttl,-ct_state_ttl, {best_no_ttl['key']})",
        "num_raw_features": len(red_no_ttl_cols),
        "val_metrics": best_no_ttl["val_metrics"],
        "test_metrics": compute_classification_metrics(y_test, no_ttl_test_p),
    })

    # 4) Negative ablation B: Drop TCP handshake/RTT group (tcprtt, synack, ackdat)
    tcp_drop = {"tcprtt", "synack", "ackdat"}
    red_no_tcp_cols = [c for c in reduced_cols if c not in tcp_drop]
    no_tcp_params = fit_unsw_preprocessor(train_df[red_no_tcp_cols])
    no_tcp_recs, no_tcp_fitted = tune_and_train_models(
        train_df[red_no_tcp_cols], y_train, val_df[red_no_tcp_cols], y_val, no_tcp_params
    )
    best_no_tcp = max(no_tcp_recs, key=lambda r: r["val_metrics"]["f1"])
    X_te_no_tcp = transform_unsw_df(
        test_df[red_no_tcp_cols], no_tcp_params, scale=best_no_tcp["needs_scaling"]
    )
    no_tcp_test_p = no_tcp_fitted[best_no_tcp["key"]].predict_proba(X_te_no_tcp)[:, 1]
    ablation_results.append({
        "ablation": f"Reduced minus TCP-RTT group (-tcprtt,-synack,-ackdat, {best_no_tcp['key']})",
        "num_raw_features": len(red_no_tcp_cols),
        "val_metrics": best_no_tcp["val_metrics"],
        "test_metrics": compute_classification_metrics(y_test, no_tcp_test_p),
    })

    # Save best reduced model + feature importances
    X_tr_red_raw = transform_unsw_df(train_df[reduced_cols], reduced_params, scale=False)
    if hasattr(best_red_model, "feature_importances_"):
        fi = {col: float(imp) for col, imp in zip(X_tr_red_raw.columns, best_red_model.feature_importances_)}
    else:
        fi = {}

    experiments_payload = {
        "dataset": "UNSW-NB15 (deduplicated, 40k stratified subsample)",
        "seed": SEED,
        "split_sizes": {"train": len(train_df), "val": len(val_df), "test": len(test_df)},
        "best_reduced_model_key": best_red_key,
        "best_reduced_model_name": f"{best_red_rec['model_family']} ({'Balanced' if best_red_rec['balanced'] else 'Unbalanced'})",
        "best_reduced_needs_scaling": best_red_rec["needs_scaling"],
        "best_reduced_feature_importances": fi,
        "models_reduced": reduced_records,
        "models_full": full_records,
        "feature_ablation": ablation_results,
    }
    with open(os.path.join(ARTIFACT_DIR, "experiments.json"), "w") as f:
        json.dump(experiments_payload, f, indent=2)

    joblib.dump(best_red_model, os.path.join(ARTIFACT_DIR, "best_reduced_model.joblib"))

    # ---------------------------------------------------------
    # PHASE 3: Calibration (Raw vs Platt vs Isotonic on VAL ONLY)
    # ---------------------------------------------------------
    print("Phase 3: Fitting Platt & Isotonic calibrators on VALIDATION only...")
    X_va_best = transform_unsw_df(val_df[reduced_cols], reduced_params, scale=best_red_rec["needs_scaling"])
    X_te_best = transform_unsw_df(test_df[reduced_cols], reduced_params, scale=best_red_rec["needs_scaling"])

    val_raw_probs = np.clip(best_red_model.predict_proba(X_va_best)[:, 1], 1e-7, 1.0 - 1e-7)
    test_raw_probs = np.clip(best_red_model.predict_proba(X_te_best)[:, 1], 1e-7, 1.0 - 1e-7)

    # Fit Platt scaling on validation logits
    val_logits = np.log(val_raw_probs / (1.0 - val_raw_probs)).reshape(-1, 1)
    platt_cal = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000, random_state=SEED)
    platt_cal.fit(val_logits, y_val)

    # Fit Isotonic calibration on validation raw probs
    iso_cal = IsotonicRegression(out_of_bounds="clip")
    iso_cal.fit(val_raw_probs, y_val)

    calibrators = {
        "raw": None,
        "platt": platt_cal,
        "isotonic": iso_cal,
    }
    calibration_rows = []
    for method, cal_obj in calibrators.items():
        val_cal = apply_calibrator_probs(val_raw_probs, cal_obj, method=method)
        test_cal = apply_calibrator_probs(test_raw_probs, cal_obj, method=method)
        val_ece, val_bins = compute_ece_and_reliability(y_val, val_cal, n_bins=10)
        test_ece, test_bins = compute_ece_and_reliability(y_test, test_cal, n_bins=10)
        calibration_rows.append({
            "method": method,
            "val_brier_score": float(brier_score_loss(y_val, val_cal)),
            "val_ece": val_ece,
            "val_reliability_bins": val_bins,
            "test_brier_score": float(brier_score_loss(y_test, test_cal)),
            "test_ece": test_ece,
            "test_reliability_bins": test_bins,
        })

    # Choose best calibrator STRICTLY by validation Brier score (tie-break: val ECE)
    best_cal_row = min(calibration_rows, key=lambda r: (r["val_brier_score"], r["val_ece"]))
    chosen_cal_method = best_cal_row["method"]
    chosen_cal_obj = calibrators[chosen_cal_method]
    print(f"Chosen calibrator (by Val Brier): {chosen_cal_method} | Val Brier={best_cal_row['val_brier_score']:.4f}, Val ECE={best_cal_row['val_ece']:.4f} | Test Brier={best_cal_row['test_brier_score']:.4f}, Test ECE={best_cal_row['test_ece']:.4f}")

    joblib.dump({"method": chosen_cal_method, "calibrator": chosen_cal_obj}, os.path.join(ARTIFACT_DIR, "calibrator.joblib"))

    with open(os.path.join(ARTIFACT_DIR, "calibration_results.json"), "w") as f:
        json.dump({
            "model_key": best_red_key,
            "chosen_method": chosen_cal_method,
            "selection_rule": "Minimum validation Brier score (tie-break: minimum validation ECE)",
            "methods": calibration_rows,
        }, f, indent=2)

    # ---------------------------------------------------------
    # PHASE 4: Routing Threshold Evaluation on Calibrated Probs
    # ---------------------------------------------------------
    print("Phase 4: Sweeping routing thresholds on calibrated VALIDATION probabilities...")
    val_cal_probs = apply_calibrator_probs(val_raw_probs, chosen_cal_obj, method=chosen_cal_method)
    test_cal_probs = apply_calibrator_probs(test_raw_probs, chosen_cal_obj, method=chosen_cal_method)

    low_grid = np.round(np.arange(0.05, 0.45, 0.05), 2)
    high_grid = np.round(np.arange(0.55, 0.96, 0.05), 2)
    val_sweep = evaluate_routing_grid(y_val, val_cal_probs, low_grid, high_grid)

    # Rule: maximize automation_rate subject to automated_error_rate <= 0.02 (2% cap);
    # if no pair meets the error target, route everything to HUMAN_REVIEW (0.0, 1.0).
    sel_low, sel_high, selected_val_point, met_cap = select_thresholds_or_human_review(
        val_sweep, max_error_rate=0.02
    )
    if met_cap:
        chosen_rule = "Maximize validation automation_rate subject to automated_error_rate <= 2.0%"
        note = "2.0% automated error cap achieved on validation."
    else:
        chosen_rule = "Fallback to 100% HUMAN_REVIEW (low=0.0, high=1.0): no threshold pair met <= 2.0% error cap"
        selected_val_point = evaluate_single_threshold(y_val, val_cal_probs, 0.0, 1.0)
        note = "No threshold pair met the <= 2.0% automated error cap; routing all cases to HUMAN_REVIEW."

    test_routing_eval = evaluate_single_threshold(y_test, test_cal_probs, sel_low, sel_high)

    # Check how many validation & test rows share an exact 12-feature vector with a training row
    train_12_keys = set(map(tuple, train_df[reduced_cols].to_numpy()))
    val_non_dup_mask = np.array([tuple(row) not in train_12_keys for row in val_df[reduced_cols].to_numpy()])
    test_non_dup_mask = np.array([tuple(row) not in train_12_keys for row in test_df[reduced_cols].to_numpy()])

    val_non_dup_metrics = compute_classification_metrics(y_val[val_non_dup_mask], val_raw_probs[val_non_dup_mask])
    test_non_dup_metrics = compute_classification_metrics(y_test[test_non_dup_mask], test_raw_probs[test_non_dup_mask])
    val_non_dup_routing = evaluate_single_threshold(y_val[val_non_dup_mask], val_cal_probs[val_non_dup_mask], sel_low, sel_high)
    test_non_dup_routing = evaluate_single_threshold(y_test[test_non_dup_mask], test_cal_probs[test_non_dup_mask], sel_low, sel_high)

    train_12_overlap_eval = {
        "val_duplicate_12_feature_rows": int((~val_non_dup_mask).sum()),
        "val_unique_rows": int(val_non_dup_mask.sum()),
        "val_unique_classification": val_non_dup_metrics,
        "val_unique_routing": val_non_dup_routing,
        "test_duplicate_12_feature_rows": int((~test_non_dup_mask).sum()),
        "test_unique_rows": int(test_non_dup_mask.sum()),
        "test_unique_classification": test_non_dup_metrics,
        "test_unique_routing": test_non_dup_routing,
    }

    # Coverage-vs-risk frontier on validation (for each automation_rate bucket or Pareto frontier)
    sorted_sweep = sorted(val_sweep, key=lambda r: (r["automation_rate"], r["automated_error_rate"]))
    pareto = []
    min_err_from_right = []
    running_min = float("inf")
    for row in reversed(sorted_sweep):
        if row["automated_error_rate"] <= running_min:
            running_min = row["automated_error_rate"]
            min_err_from_right.append(row)
    pareto = list(reversed(min_err_from_right))

    routing_payload = {
        "model_key": best_red_key,
        "calibrator_method": chosen_cal_method,
        "selection_rule": chosen_rule,
        "honest_note": note,
        "selected_low_threshold": sel_low,
        "selected_high_threshold": sel_high,
        "validation_at_selected": selected_val_point,
        "test_at_selected": test_routing_eval,
        "train_12_feature_overlap_eval": train_12_overlap_eval,
        "met_error_target": met_cap,
        "validation_sweep": val_sweep,
        "validation_pareto_frontier": pareto,
    }
    with open(os.path.join(ARTIFACT_DIR, "routing_eval.json"), "w") as f:
        json.dump(routing_payload, f, indent=2)

    print(f"Selected Thresholds -> low={sel_low}, high={sel_high}")
    print(f"Validation Routing -> automation={selected_val_point['automation_rate']:.3f}, auto_err={selected_val_point['automated_error_rate']:.3f}, human_review={selected_val_point['human_review_rate']:.3f}")
    print(f"Test Routing (1x eval) -> automation={test_routing_eval['automation_rate']:.3f}, auto_err={test_routing_eval['automated_error_rate']:.3f}, false_clears={test_routing_eval['false_clears']}, false_escalates={test_routing_eval['false_escalates']}")


if __name__ == "__main__":
    main()
