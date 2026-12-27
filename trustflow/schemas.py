"""Shared schemas and CSV validation for the UNSW-NB15 dataset."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Tuple
import pandas as pd
from pydantic import BaseModel, Field, ValidationError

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


def get_required_columns(dataset: str = "unsw_nb15") -> List[str]:
    if dataset != "unsw_nb15":
        raise ValueError(f"Unsupported dataset schema: {dataset}. Only 'unsw_nb15' is supported.")
    return list(UNSW_REDUCED_COLS)


def validate_csv_dataframe(
    df: pd.DataFrame,
    dataset: str = "unsw_nb15",
) -> Tuple[List[int], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Validate a DataFrame row-by-row against UNSWReducedFeatures.

    Returns:
        valid_indices: 1-based data row indices of valid rows
        valid_records: validated model_dump() dicts for valid rows
        row_errors: list of {"row_index": int, "errors": [str, ...]}
    """
    required_cols = get_required_columns(dataset)
    missing_cols = [c for c in required_cols if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns for '{dataset}': {', '.join(missing_cols)}")

    valid_indices: List[int] = []
    valid_records: List[Dict[str, Any]] = []
    row_errors: List[Dict[str, Any]] = []

    for pos, (_, row) in enumerate(df.iterrows(), start=1):
        raw_dict = {col: _normalize_cell(row[col]) for col in required_cols}
        try:
            validated = UNSWReducedFeatures(**raw_dict)
            valid_indices.append(pos)
            valid_records.append(validated.model_dump())
        except ValidationError as exc:
            msgs = [
                f"{'.'.join(str(p) for p in err['loc'])}: {err['msg']}"
                for err in exc.errors()
            ]
            row_errors.append({"row_index": pos, "errors": msgs})

    return valid_indices, valid_records, row_errors
