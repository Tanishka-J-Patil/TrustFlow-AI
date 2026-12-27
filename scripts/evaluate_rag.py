"""Phase 5: Evaluate separate train-only RAG indexes per dataset (UNSW-NB15 & Demo).

- UNSW-NB15 RAG index: built strictly from UNSW train.csv (2,000 stratified train rows);
  evaluated on 500 stratified queries from UNSW val.csv (zero train/val overlap).
- Demo RAG index: built strictly from Demo 70% train split (1,400 rows);
  evaluated on the 300-row Demo val split.
- Compares R0 (no retrieval), R1 (top-3), R2 (top-5) with precision@k, mean_similarity,
  cross-dataset leakage check, llm_available_rate, and rule-based grounding_pass_rate.
"""

from __future__ import annotations

import json
import os
import sys
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from sklearn.model_selection import train_test_split

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from trustflow.preprocessing import DEMO_FEATURE_COLS
from trustflow.rag import (
    RAGEngine,
    check_explanation_grounding,
    format_features_text,
    generate_grounded_explanation,
    load_embedding_model,
    sanitize_json_value,
)
from trustflow.schemas import UNSW_REDUCED_COLS
from trustflow.seeding import DEMO_CSV, load_seed_records

SEED = 42
UNSW_VAL_CSV = os.path.join(ROOT_DIR, "data", "unsw_nb15", "splits", "val.csv")
UNSW_QUERY_SIZE = 500
LLM_SAMPLE_SIZE = 10
ARTIFACT_PATH = os.path.join(ROOT_DIR, "artifacts", "rag_eval.json")


def _load_demo_val_queries() -> List[Dict[str, Any]]:
    df = pd.read_csv(DEMO_CSV).drop_duplicates().drop_duplicates(subset=["event_id"], keep="first").reset_index(drop=True)
    _, temp_df = train_test_split(df, test_size=0.30, stratify=df["attack_label"], random_state=SEED)
    val_df, _ = train_test_split(temp_df, test_size=0.50, stratify=temp_df["attack_label"], random_state=SEED)
    val_df = val_df.reset_index(drop=True)
    return [
        {
            "case_id": str(row["event_id"]),
            "dataset": "demo",
            "input_data": sanitize_json_value({c: row[c] for c in DEMO_FEATURE_COLS}),
            "attack_label": int(row["attack_label"]),
        }
        for _, row in val_df.iterrows()
    ]


def _load_unsw_val_queries() -> List[Dict[str, Any]]:
    df = pd.read_csv(UNSW_VAL_CSV).reset_index(drop=True)
    df["orig_val_idx"] = df.index
    if len(df) > UNSW_QUERY_SIZE:
        df, _ = train_test_split(df, train_size=UNSW_QUERY_SIZE, stratify=df["label"], random_state=SEED)
    df = df.reset_index(drop=True)
    return [
        {
            "case_id": f"UNSW_VAL_{int(row['orig_val_idx']):05d}",
            "dataset": "unsw_nb15",
            "input_data": sanitize_json_value({c: row[c] for c in UNSW_REDUCED_COLS}),
            "attack_label": int(row["label"]),
        }
        for _, row in df.iterrows()
    ]


def _feature_key(feat_dict: Dict[str, Any]) -> tuple:
    return tuple((k, None if v is None else str(v)) for k, v in sorted(feat_dict.items()))


def evaluate_dataset_rag(
    dataset_name: str,
    index_records: List[Dict[str, Any]],
    query_records: List[Dict[str, Any]],
    emb_model: Any,
) -> Dict[str, Any]:
    rag = RAGEngine(model=emb_model, dataset=dataset_name)
    rag.load_from_records(index_records)

    # Exclude any held-out query whose exact feature vector appears in the index
    index_feat_keys = {_feature_key(sanitize_json_value(r["input_data"])) for r in index_records}
    raw_query_count = len(query_records)
    filtered_queries = [
        q for q in query_records
        if _feature_key(sanitize_json_value(q["input_data"])) not in index_feat_keys
    ]
    excluded_overlap_count = raw_query_count - len(filtered_queries)
    query_records = filtered_queries

    q_labels = [int(r["attack_label"]) for r in query_records]
    _, llm_queries = train_test_split(
        query_records, test_size=LLM_SAMPLE_SIZE, stratify=q_labels, random_state=SEED
    )
    llm_query_ids = {q["case_id"] for q in llm_queries}

    q_texts = [format_features_text(sanitize_json_value(q["input_data"])) for q in query_records]
    q_embs = np.asarray(emb_model.encode(q_texts, batch_size=256, show_progress_bar=False), dtype=np.float32)
    q_norms = np.linalg.norm(q_embs, axis=1, keepdims=True)
    q_norms[q_norms <= 1e-12] = 1.0
    q_units = q_embs / q_norms
    sim_matrix = q_units @ rag.embedding_matrix.T

    configs = [
        {"name": "R0_no_retrieval", "top_k": 0},
        {"name": "R1_top3", "top_k": 3},
        {"name": "R2_top5", "top_k": 5},
    ]

    results = []
    cross_dataset_hits = 0

    for cfg in configs:
        k = cfg["top_k"]
        precisions: List[float] = []
        sims: List[float] = []
        grounding_checks: List[Dict[str, Any]] = []
        llm_available = 0

        for idx, q in enumerate(query_records):
            q_feat = sanitize_json_value(q["input_data"])
            q_label = int(q["attack_label"])
            if k > 0:
                row_sims = sim_matrix[idx]
                top_idx = np.argsort(-row_sims)[:k]
                retrieved = []
                for j in top_idx:
                    meta = rag.metadata[int(j)]
                    if meta.get("dataset") != dataset_name:
                        cross_dataset_hits += 1
                    retrieved.append({
                        "case_id": meta["case_id"],
                        "dataset": meta["dataset"],
                        "features": meta["features"],
                        "attack_label": meta["attack_label"],
                        "human_decision": meta["human_decision"],
                        "similarity": float(row_sims[int(j)]),
                    })
                mean_sim = float(np.mean([r["similarity"] for r in retrieved]))
                p_at_k = float(np.mean([1.0 if int(r["attack_label"]) == q_label else 0.0 for r in retrieved]))
                precisions.append(p_at_k)
                sims.append(mean_sim)
            else:
                retrieved = []

            if q["case_id"] in llm_query_ids:
                pred_lbl = "Attack" if q_label == 1 else "Normal"
                expl, status = generate_grounded_explanation(
                    prediction=pred_lbl,
                    evidence=retrieved,
                    query_features=q_feat,
                )
                if status == "available":
                    llm_available += 1
                g_check = check_explanation_grounding(expl, retrieved)
                grounding_checks.append({
                    "case_id": q["case_id"],
                    "status": status,
                    "explanation_preview": expl[:180],
                    **g_check,
                })

        available_checks = [g for g in grounding_checks if g["status"] == "available"]
        grounded_pass = sum(1 for g in available_checks if g["is_grounded"])
        available_count = len(available_checks)
        pass_rate = float(grounded_pass / available_count) if available_count > 0 else None
        row_res = {
            "config": cfg["name"],
            "top_k": k,
            "num_retrieval_queries": len(query_records),
            "precision_at_k": float(np.mean(precisions)) if precisions else None,
            "mean_similarity": float(np.mean(sims)) if sims else None,
            "num_llm_queries": len(grounding_checks),
            "available_llm_queries": available_count,
            "grounding_passed_count": grounded_pass,
            "llm_available_rate": float(llm_available / len(grounding_checks)) if grounding_checks else 0.0,
            "grounding_pass_rate": pass_rate,
            "grounding_samples": grounding_checks,
        }
        results.append(row_res)
        g_str = f"{grounded_pass}/{available_count} ({pass_rate:.2f})" if pass_rate is not None else "0/0 (N/A)"
        print(
            f"[{dataset_name}] {cfg['name']:16s} | P@k={row_res['precision_at_k']} | "
            f"mean_sim={row_res['mean_similarity']} | llm_avail={row_res['llm_available_rate']:.2f} | "
            f"grounded_over_avail={g_str}",
            flush=True,
        )

    return {
        "dataset": dataset_name,
        "index_corpus_size": len(index_records),
        "raw_query_count": raw_query_count,
        "excluded_overlapping_queries": excluded_overlap_count,
        "heldout_query_size": len(query_records),
        "llm_sample_size": len(llm_queries),
        "cross_dataset_hits": cross_dataset_hits,
        "results": results,
    }


def main() -> None:
    load_dotenv(os.path.join(ROOT_DIR, ".env"))
    os.makedirs(os.path.dirname(ARTIFACT_PATH), exist_ok=True)
    emb_model = load_embedding_model("all-MiniLM-L6-v2")

    unsw_eval = evaluate_dataset_rag(
        "unsw_nb15",
        load_seed_records("unsw_nb15", model=emb_model),
        _load_unsw_val_queries(),
        emb_model,
    )
    demo_eval = evaluate_dataset_rag(
        "demo",
        load_seed_records("demo", model=emb_model),
        _load_demo_val_queries(),
        emb_model,
    )

    payload = {
        "seed": SEED,
        "embedding_model": "all-MiniLM-L6-v2",
        "default_dataset": "unsw_nb15",
        "index_corpus_size": unsw_eval["index_corpus_size"],
        "heldout_query_size": unsw_eval["heldout_query_size"],
        "llm_sample_size": unsw_eval["llm_sample_size"],
        "results": unsw_eval["results"],
        "datasets": {
            "unsw_nb15": unsw_eval,
            "demo": demo_eval,
        },
    }
    with open(ARTIFACT_PATH, "w") as f:
        json.dump(payload, f, indent=2)


if __name__ == "__main__":
    main()
