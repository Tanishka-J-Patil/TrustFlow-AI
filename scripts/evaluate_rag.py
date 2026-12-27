"""Evaluate UNSW-NB15 train-only RAG index (R0 no retrieval, R1 top-3, R2 top-5).

- Index: 2,000 stratified rows from data/unsw_nb15/splits/train.csv.
- Queries: 500 stratified rows from data/unsw_nb15/splits/val.csv, excluding any
  query whose exact 12-feature vector appears in the index.
- Grounding pass rate is computed strictly over status == 'available' LLM responses.
"""

from __future__ import annotations

import json
import os
import sys
import time
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from sklearn.model_selection import train_test_split

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from trustflow.rag import (
    RAGEngine,
    check_explanation_grounding,
    format_features_text,
    generate_grounded_explanation,
    load_embedding_model,
    sanitize_json_value,
)
from trustflow.schemas import UNSW_REDUCED_COLS
from trustflow.seeding import load_seed_records

SEED = 42
UNSW_VAL_CSV = os.path.join(ROOT_DIR, "data", "unsw_nb15", "splits", "val.csv")
UNSW_QUERY_SIZE = 500
LLM_SAMPLE_SIZE = 10
ARTIFACT_PATH = os.path.join(ROOT_DIR, "artifacts", "rag_eval.json")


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


def evaluate_unsw_rag(
    index_records: List[Dict[str, Any]],
    query_records: List[Dict[str, Any]],
    emb_model: Any,
) -> Dict[str, Any]:
    rag = RAGEngine(model=emb_model, dataset="unsw_nb15")
    rag.load_from_records(index_records)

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

    # Analytical random-retrieval baseline P@k
    idx_pos = float(np.mean([int(r["attack_label"]) for r in index_records]))
    qry_pos = float(np.mean(q_labels))
    random_baseline_p_at_k = idx_pos * qry_pos + (1.0 - idx_pos) * (1.0 - qry_pos)

    configs = [
        {"name": "R0_no_retrieval", "top_k": 0},
        {"name": "R1_top3", "top_k": 3},
        {"name": "R2_top5", "top_k": 5},
    ]

    results = []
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
                retrieved = [
                    {
                        "case_id": rag.metadata[int(j)]["case_id"],
                        "dataset": "unsw_nb15",
                        "features": rag.metadata[int(j)]["features"],
                        "attack_label": rag.metadata[int(j)]["attack_label"],
                        "human_decision": rag.metadata[int(j)]["human_decision"],
                        "similarity": float(row_sims[int(j)]),
                    }
                    for j in top_idx
                ]
                mean_sim = float(np.mean([r["similarity"] for r in retrieved]))
                p_at_k = float(np.mean([1.0 if int(r["attack_label"]) == q_label else 0.0 for r in retrieved]))
                precisions.append(p_at_k)
                sims.append(mean_sim)
            else:
                retrieved = []

            if q["case_id"] in llm_query_ids:
                pred_lbl = "Attack" if q_label == 1 else "Normal"
                time.sleep(2.0)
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
            f"[unsw_nb15] {cfg['name']:16s} | P@k={row_res['precision_at_k']} | "
            f"mean_sim={row_res['mean_similarity']} | llm_avail={row_res['llm_available_rate']:.2f} | "
            f"grounded_over_avail={g_str}",
            flush=True,
        )

    return {
        "seed": SEED,
        "embedding_model": "all-MiniLM-L6-v2",
        "dataset": "unsw_nb15",
        "index_corpus_size": len(index_records),
        "raw_query_count": raw_query_count,
        "excluded_overlapping_queries": excluded_overlap_count,
        "heldout_query_size": len(query_records),
        "llm_sample_size": len(llm_queries),
        "random_baseline_p_at_k": float(random_baseline_p_at_k),
        "results": results,
    }


def main() -> None:
    load_dotenv(os.path.join(ROOT_DIR, ".env"))
    os.makedirs(os.path.dirname(ARTIFACT_PATH), exist_ok=True)
    emb_model = load_embedding_model("all-MiniLM-L6-v2")
    payload = evaluate_unsw_rag(
        load_seed_records("unsw_nb15", model=emb_model),
        _load_unsw_val_queries(),
        emb_model,
    )
    with open(ARTIFACT_PATH, "w") as f:
        json.dump(payload, f, indent=2)


if __name__ == "__main__":
    main()
