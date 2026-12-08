"""Shared schemas and CSV validation for Demo and UNSW-NB15 datasets."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Tuple
import math
import pandas as pd
from pydantic import BaseModel, Field, ValidationError

from trustflow.preprocessing import DEMO_FEATURE_COLS


UNSW_REDUCED_COLS: List[str] = [
    "sttl",
    "ct_state_ttl",
    "tcprtt",
    "dttl",
    "ct_srv_dst",
    "ackdat",
    "dload",
    "ct_dst_src_ltm",
    "synack",
    "dinpkt",
    "sbytes",
    "rate",
]


class EventFeatures(BaseModel):
    network_bytes: float = Field(..., ge=0)
    connection_duration_sec: float = Field(..., ge=0)
    failed_login_count: float = Field(..., ge=0)
    unique_ports_contacted: int = Field(..., ge=0)
    outbound_connections: int = Field(..., ge=0)
    unusual_login_hour: int = Field(..., ge=0, le=1)
    payload_size_kb: float = Field(..., ge=0)
    reputation_score: float = Field(..., ge=0, le=100)
    previous_incidents: int = Field(..., ge=0)
    connection_frequency: float = Field(..., ge=0)
    protocol_type: Literal["TCP", "UDP", "ICMP"]
    is_foreign_location: int = Field(..., ge=0, le=1)


class UNSWReducedFeatures(BaseModel):
    sttl: float = Field(..., ge=0, le=255)
    ct_state_ttl: float = Field(..., ge=0)
    tcprtt: float = Field(..., ge=0)
    dttl: float = Field(..., ge=0, le=255)
    ct_srv_dst: float = Field(..., ge=0)
    ackdat: float = Field(..., ge=0)
    dload: float = Field(..., ge=0)
    ct_dst_src_ltm: float = Field(..., ge=0)
    synack: float = Field(..., ge=0)
    dinpkt: float = Field(..., ge=0)
    sbytes: float = Field(..., ge=0)
    rate: float = Field(..., ge=0)


def _normalize_cell(val: Any) -> Any:
    if val is None:
        return None
    if isinstance(val, float) and (math.isnan(val) or math.isinf(val)):
        return None
    if pd.isna(val):
        return None
    if isinstance(val, str):
        s = val.strip()
        return s if s != "" else None
    return val


def get_required_columns(dataset: str) -> List[str]:
    if dataset == "demo":
        return list(DEMO_FEATURE_COLS)
    if dataset == "unsw_nb15":
        return list(UNSW_REDUCED_COLS)
    raise ValueError(f"Unsupported dataset schema: {dataset}")


def validate_csv_dataframe(
    df: pd.DataFrame,
    dataset: str = "demo",
) -> Tuple[List[int], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Validate a DataFrame row-by-row against the target Pydantic schema.

    Returns:
        valid_indices: 1-based data row indices of valid rows
        valid_records: validated model_dump() dicts for valid rows
        row_errors: list of {"row_index": int, "errors": [str, ...]}
    """
    required_cols = get_required_columns(dataset)
    missing_cols = [c for c in required_cols if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns for '{dataset}': {', '.join(missing_cols)}")

    model_cls = EventFeatures if dataset == "demo" else UNSWReducedFeatures

    valid_indices: List[int] = []
    valid_records: List[Dict[str, Any]] = []
    row_errors: List[Dict[str, Any]] = []

    for pos, (_, row) in enumerate(df.iterrows(), start=1):
        raw_dict = {col: _normalize_cell(row[col]) for col in required_cols}
        if dataset == "demo" and isinstance(raw_dict.get("protocol_type"), str):
            raw_dict["protocol_type"] = raw_dict["protocol_type"].upper()
        try:
            validated = model_cls(**raw_dict)
            valid_indices.append(pos)
            valid_records.append(validated.model_dump())
        except ValidationError as exc:
            msgs = [
                f"{'.'.join(str(p) for p in err['loc'])}: {err['msg']}"
                for err in exc.errors()
            ]
            row_errors.append({"row_index": pos, "errors": msgs})

    return valid_indices, valid_records, row_errors
