"""Prepare reproducible UNSW-NB15 splits deduplicated on the 12 model features.

- Drops id and attack_cat before deduplication.
- Groups by the 12 model features (UNSW_REDUCED_COLS):
  * Reports how many 12-feature groups have conflicting labels (0 and 1).
  * Drops all conflicting-label groups so no ambiguous 12-feature vectors enter splits.
  * Deduplicates remaining rows on UNSW_REDUCED_COLS (keep='first').
- Creates stratified 40,000-row subsample -> 70/15/15 Train/Val/Test splits (SEED=42).
- Fits all preprocessing parameters strictly on the TRAIN split.
"""

from __future__ import annotations

import json
import os
import sys
from collections import defaultdict

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from trustflow.preprocessing import fit_unsw_preprocessor, transform_unsw_df
from trustflow.schemas import UNSW_REDUCED_COLS

RAW_TRAIN = os.path.join(ROOT_DIR, "data", "unsw_nb15", "raw", "train.csv")
RAW_TEST = os.path.join(ROOT_DIR, "data", "unsw_nb15", "raw", "test.csv")
SPLIT_DIR = os.path.join(ROOT_DIR, "data", "unsw_nb15", "splits")
ARTIFACT_DIR = os.path.join(ROOT_DIR, "artifacts", "unsw_nb15")

SEED = 42
SUBSAMPLE_SIZE = 40000


def _map_encoded_to_raw(encoded_col: str, raw_cols: list[str]) -> str:
    if encoded_col.endswith("_was_missing"):
        base = encoded_col[: -len("_was_missing")]
        if base in raw_cols:
            return base
    if "__" in encoded_col:
        prefix = encoded_col.split("__", 1)[0]
        if prefix in raw_cols:
            return prefix
    return encoded_col


def main() -> None:
    os.makedirs(SPLIT_DIR, exist_ok=True)
    os.makedirs(ARTIFACT_DIR, exist_ok=True)

    df_a = pd.read_csv(RAW_TRAIN)
    df_b = pd.read_csv(RAW_TEST)
    df_raw = pd.concat([df_a, df_b], ignore_index=True)
    raw_total = len(df_raw)

    attack_cat_counts_raw = df_raw["attack_cat"].value_counts(dropna=False).to_dict()
    service_dash_count = int((df_raw["service"] == "-").sum())
    null_counts_raw = {k: int(v) for k, v in df_raw.isna().sum().items() if v > 0}

    feature_cols = [c for c in df_raw.columns if c not in ("id", "attack_cat", "label")]
    df_clean = df_raw[feature_cols + ["label"]].copy()

    # Analyze and handle conflicting labels on identical 12-feature vectors BEFORE splitting
    grp = df_clean.groupby(UNSW_REDUCED_COLS, dropna=False)["label"].agg(["size", "nunique", "mean"])
    total_unique_12_groups = len(grp)
    conf_grp = grp[grp["nunique"] > 1]
    conflicting_groups_count = int(len(conf_grp))
    conflicting_rows_count = int(conf_grp["size"].sum())
    conflicting_tie_groups = int((conf_grp["mean"] == 0.5).sum())
    conflicting_majority_groups = int((conf_grp["mean"] != 0.5).sum())

    # Drop all rows belonging to conflicting 12-feature groups
    conflict_keys = set(conf_grp.index)
    is_conflict = [tuple(row) in conflict_keys for row in df_clean[UNSW_REDUCED_COLS].to_numpy()]
    df_consistent = df_clean.loc[~pd.Series(is_conflict, index=df_clean.index)].copy()

    # Deduplicate strictly on the 12 model features before splitting
    df_dedup = df_consistent.drop_duplicates(subset=UNSW_REDUCED_COLS, keep="first").reset_index(drop=True)
    dedup_total = len(df_dedup)
    non_conflicting_duplicates_removed = int(len(df_consistent) - dedup_total)

    # Stratified subsample for reproducible tractable experimentation
    if dedup_total > SUBSAMPLE_SIZE:
        df_sub, _ = train_test_split(
            df_dedup,
            train_size=SUBSAMPLE_SIZE,
            stratify=df_dedup["label"],
            random_state=SEED,
        )
        df_sub = df_sub.reset_index(drop=True)
    else:
        df_sub = df_dedup

    # Stratified 70 / 15 / 15 split
    train_df, temp_df = train_test_split(
        df_sub, test_size=0.30, stratify=df_sub["label"], random_state=SEED
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.50, stratify=temp_df["label"], random_state=SEED
    )

    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    # Assert zero 12-feature overlap across splits
    tr_k = set(map(tuple, train_df[UNSW_REDUCED_COLS].to_numpy()))
    va_k = set(map(tuple, val_df[UNSW_REDUCED_COLS].to_numpy()))
    te_k = set(map(tuple, test_df[UNSW_REDUCED_COLS].to_numpy()))
    assert len(tr_k & va_k) == 0, "Train/Val 12-feature overlap detected!"
    assert len(tr_k & te_k) == 0, "Train/Test 12-feature overlap detected!"
    assert len(va_k & te_k) == 0, "Val/Test 12-feature overlap detected!"

    train_df.to_csv(os.path.join(SPLIT_DIR, "train.csv"), index=False)
    val_df.to_csv(os.path.join(SPLIT_DIR, "val.csv"), index=False)
    test_df.to_csv(os.path.join(SPLIT_DIR, "test.csv"), index=False)

    X_train = train_df[feature_cols]
    y_train = train_df["label"].astype(int)

    # Fit full preprocessor on TRAIN only (for full-feature ablation)
    full_params = fit_unsw_preprocessor(X_train)
    X_train_enc = transform_unsw_df(X_train, full_params, scale=False)

    # Record TRAIN-only feature importance ranking on the clean split
    selector_rf = RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced",
        random_state=SEED,
        n_jobs=-1,
    )
    selector_rf.fit(X_train_enc, y_train)

    raw_importance = defaultdict(float)
    for enc_col, imp in zip(X_train_enc.columns, selector_rf.feature_importances_):
        raw_col = _map_encoded_to_raw(enc_col, feature_cols)
        raw_importance[raw_col] += float(imp)
    ranked_features = sorted(raw_importance.items(), key=lambda kv: kv[1], reverse=True)

    # Fit reduced 12-feature preprocessor on TRAIN only
    selected_features = list(UNSW_REDUCED_COLS)
    reduced_params = fit_unsw_preprocessor(train_df[selected_features])

    reduced_schema = {}
    for col in selected_features:
        s = pd.to_numeric(train_df[col], errors="coerce")
        is_int = bool(pd.api.types.is_integer_dtype(train_df[col]))
        reduced_schema[col] = {
            "type": "int" if is_int else "float",
            "min": 0.0 if float(s.min()) >= 0 else float(s.min()),
            "train_median": float(s.median()),
            "train_p99": float(s.quantile(0.99)),
            "example": int(s.median()) if is_int else round(float(s.median()), 4),
        }
    reduced_params["validation_schema"] = reduced_schema

    with open(os.path.join(ARTIFACT_DIR, "preprocessing_full.json"), "w") as f:
        json.dump(full_params, f, indent=2)

    with open(os.path.join(ARTIFACT_DIR, "preprocessing_reduced.json"), "w") as f:
        json.dump(reduced_params, f, indent=2)

    summary = {
        "seed": SEED,
        "raw_combined_rows": int(raw_total),
        "raw_files": {"train_csv": len(df_a), "test_csv": len(df_b)},
        "raw_null_counts": null_counts_raw,
        "service_dash_placeholder_count": service_dash_count,
        "raw_attack_cat_counts": {str(k): int(v) for k, v in attack_cat_counts_raw.items()},
        "dedup_key": "12_model_features",
        "unique_12_feature_groups": int(total_unique_12_groups),
        "conflicting_12_feature_groups": conflicting_groups_count,
        "conflicting_12_feature_exact_ties": conflicting_tie_groups,
        "conflicting_12_feature_majority_groups": conflicting_majority_groups,
        "conflicting_rows_dropped": conflicting_rows_count,
        "non_conflicting_duplicates_removed": non_conflicting_duplicates_removed,
        "deduplicated_rows": int(dedup_total),
        "duplicates_removed": int(raw_total - dedup_total),
        "subsampled_rows": int(len(df_sub)),
        "splits": {
            "train": {
                "rows": int(len(train_df)),
                "label_0": int((train_df["label"] == 0).sum()),
                "label_1": int((train_df["label"] == 1).sum()),
            },
            "val": {
                "rows": int(len(val_df)),
                "label_0": int((val_df["label"] == 0).sum()),
                "label_1": int((val_df["label"] == 1).sum()),
            },
            "test": {
                "rows": int(len(test_df)),
                "label_0": int((test_df["label"] == 0).sum()),
                "label_1": int((test_df["label"] == 1).sum()),
            },
        },
        "train_ranked_features": [{"feature": k, "importance": v} for k, v in ranked_features],
        "selected_reduced_features": selected_features,
    }
    with open(os.path.join(ARTIFACT_DIR, "dataset_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print("UNSW-NB15 12-feature deduplication complete!")
    print(
        f"Raw: {raw_total} -> Conflicting 12-feat groups dropped: {conflicting_groups_count} "
        f"({conflicting_rows_count} rows; {conflicting_tie_groups} ties) -> "
        f"Clean unique 12-feat rows: {dedup_total} -> Subsampled: {len(df_sub)}"
    )
    print(f"Splits -> Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")


if __name__ == "__main__":
    main()
