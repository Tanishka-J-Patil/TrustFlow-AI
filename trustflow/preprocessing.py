"""Shared preprocessing utilities for TrustFlow AI (Demo & UNSW-NB15 schemas).

All training, evaluation, single-event prediction, and CSV batch ingestion
call these functions so there is zero duplicated preprocessing logic.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

DEMO_NUMERIC_COLS: List[str] = [
    "network_bytes",
    "connection_duration_sec",
    "failed_login_count",
    "payload_size_kb",
    "reputation_score",
    "connection_frequency",
]

DEMO_PROTOCOLS: List[str] = ["TCP", "UDP", "ICMP"]

DEMO_FEATURE_COLS: List[str] = [
    "network_bytes",
    "connection_duration_sec",
    "failed_login_count",
    "unique_ports_contacted",
    "outbound_connections",
    "unusual_login_hour",
    "payload_size_kb",
    "reputation_score",
    "previous_incidents",
    "connection_frequency",
    "protocol_type",
    "is_foreign_location",
]

UNSW_CATEGORICAL_COLS: List[str] = ["proto", "service", "state"]


def preprocess_demo_df(
    df_in: pd.DataFrame,
    imputation_values: Dict[str, float],
    outlier_bounds: Dict[str, List[float]],
    for_rf: bool = False,
    expected_columns: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Transform raw Demo-schema rows into model-ready feature matrix."""
    df = df_in.copy()

    # One-hot encode protocol_type deterministically
    proto_series = df["protocol_type"].astype(str).str.upper()
    for proto in DEMO_PROTOCOLS:
        df[f"protocol_type_{proto}"] = (proto_series == proto).astype(int)
    df.drop(columns=["protocol_type"], inplace=True)

    for col in DEMO_NUMERIC_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        df[f"{col}_was_missing"] = df[col].isna().astype(int)

    if for_rf:
        for col in DEMO_NUMERIC_COLS:
            df[col] = df[col].fillna(imputation_values[col])

    for col in DEMO_NUMERIC_COLS:
        lower, upper = outlier_bounds[col]
        df[f"{col}_is_outlier"] = ((df[col] < lower) | (df[col] > upper)).astype(int)
        df[col] = np.clip(df[col], lower, upper)

    if expected_columns is not None:
        df = df.reindex(columns=expected_columns, fill_value=0)

    return df


def fit_unsw_preprocessor(
    X_train: pd.DataFrame,
    top_k_categories: Optional[Dict[str, int]] = None,
) -> Dict[str, Any]:
    """Fit all UNSW-NB15 preprocessing parameters strictly on the training split."""
    if top_k_categories is None:
        top_k_categories = {"proto": 10, "service": 12, "state": 6}

    cat_cols = [c for c in UNSW_CATEGORICAL_COLS if c in X_train.columns]
    num_cols = [c for c in X_train.columns if c not in cat_cols]

    cat_categories: Dict[str, List[str]] = {}
    for col in cat_cols:
        series = X_train[col].fillna("MISSING").astype(str).str.strip()
        series = series.replace({"": "MISSING", "-": "UNKNOWN"})
        k = top_k_categories.get(col, 10)
        top_cats = series.value_counts().head(k).index.tolist()
        cat_categories[col] = top_cats

    medians: Dict[str, float] = {}
    clip_bounds: Dict[str, List[float]] = {}
    for col in num_cols:
        s = pd.to_numeric(X_train[col], errors="coerce")
        med = float(s.median()) if not s.dropna().empty else 0.0
        medians[col] = med
        s_filled = s.fillna(med)
        low = float(s_filled.quantile(0.005))
        high = float(s_filled.quantile(0.995))
        if high < low:
            low, high = high, low
        clip_bounds[col] = [low, high]

    # Build transformed training matrix to record exact encoded column names and scaler stats
    base_params: Dict[str, Any] = {
        "raw_columns": list(X_train.columns),
        "categorical_columns": cat_cols,
        "numeric_columns": num_cols,
        "cat_categories": cat_categories,
        "medians": medians,
        "clip_bounds": clip_bounds,
    }
    X_enc = transform_unsw_df(X_train, base_params, scale=False)
    scaler_mean = {c: float(X_enc[c].mean()) for c in X_enc.columns}
    scaler_scale = {}
    for c in X_enc.columns:
        std = float(X_enc[c].std(ddof=0))
        scaler_scale[c] = std if std > 1e-12 else 1.0

    base_params["encoded_columns"] = list(X_enc.columns)
    base_params["scaler_mean"] = scaler_mean
    base_params["scaler_scale"] = scaler_scale
    return base_params


def transform_unsw_df(
    X_in: pd.DataFrame,
    params: Dict[str, Any],
    scale: bool = False,
) -> pd.DataFrame:
    """Transform raw UNSW-NB15 rows using train-fitted preprocessing parameters."""
    df = X_in.copy()
    cat_cols: List[str] = params["categorical_columns"]
    num_cols: List[str] = params["numeric_columns"]
    cat_categories: Dict[str, List[str]] = params["cat_categories"]
    medians: Dict[str, float] = params["medians"]
    clip_bounds: Dict[str, List[float]] = params["clip_bounds"]

    out_parts: Dict[str, Any] = {}

    for col in num_cols:
        s = pd.to_numeric(df[col], errors="coerce")
        out_parts[f"{col}_was_missing"] = s.isna().astype(int).to_numpy()
        s_filled = s.fillna(medians[col])
        low, high = clip_bounds[col]
        out_parts[col] = np.clip(s_filled.to_numpy(dtype=float), low, high)

    for col in cat_cols:
        s = df[col].fillna("MISSING").astype(str).str.strip()
        s = s.replace({"": "MISSING", "-": "UNKNOWN"})
        known = cat_categories[col]
        for cat in known:
            out_parts[f"{col}__{cat}"] = (s == cat).astype(int).to_numpy()
        out_parts[f"{col}__OTHER"] = (~s.isin(known)).astype(int).to_numpy()

    out = pd.DataFrame(out_parts, index=df.index)
    if "encoded_columns" in params:
        out = out.reindex(columns=params["encoded_columns"], fill_value=0.0)

    if scale:
        mean_map = params["scaler_mean"]
        scale_map = params["scaler_scale"]
        for c in out.columns:
            out[c] = (out[c] - mean_map[c]) / scale_map[c]

    return out
