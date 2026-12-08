"""Phase 5: Evaluate RAG configurations R0 (no retrieval), R1 (top-3), and R2 (top-5).

Metrics:
- precision@k: fraction of retrieved top-k neighbors whose label equals the query true label
- mean_similarity: average cosine similarity across retrieved neighbors
- grounding_pass_rate: rule-based check that all cited case IDs, similarity scores, and
  evidence-attributed labels appear in the retrieved set
- llm_available_rate: fraction of queries returning an available LLM explanation
"""

from __future__ import annotations

import json
import os
import sys
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from pymongo import MongoClient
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
    sanitize_json_value,
)

SEED = 42
LLM_SAMPLE_SIZE = 10
ARTIFACT_PATH = os.path.join(ROOT_DIR, "artifacts", "rag_eval.json")


def load_corpus_records() -> List[Dict[str, Any]]:
    load_dotenv(os.path.join(ROOT_DIR, ".env"))
    mongo_uri = os.getenv("MONGO_URI")
    if mongo_uri:
        try:
            client = MongoClient(mongo_uri, serverSelectionTimeoutMS=3000)
            db = client.trustflow
            docs = list(db.historical_cases.find({}, {"_id": 0}))
            if docs:
                return docs
        except Exception:
            pass

    # Fallback to local CSV if MongoDB isn't populated
    csv_path = os.path.join(ROOT_DIR, "trustflow_cybersecurity_event_dataset_2000_full.csv")
    df = pd.read_csv(csv_path).drop_duplicates(subset=["event_id"], keep="first").reset_index(drop=True)
    engine = RAGEngine()
    texts = [format_features_text({c: row[c] for c in DEMO_FEATURE_COLS}) for _, row in df.iterrows()]
    embs = engine.model.encode(texts, batch_size=128, show_progress_bar=False)
    records = []
    for idx, row in df.iterrows():
        records.append({
            "case_id": row["event_id"],
            "input_data": sanitize_json_value({c: row[c] for c in DEMO_FEATURE_COLS}),
            "attack_label": int(row["attack_label"]),
            "human_decision": "Attack" if int(row["attack_label"]) == 1 else "Normal",
            "embedding": [float(x) for x in embs[idx]],
        })
    return records


def main() -> None:
    os.makedirs(os.path.dirname(ARTIFACT_PATH), exist_ok=True)
    records = load_corpus_records()
    labels = [int(r["attack_label"]) for r in records]

    index_records, query_records = train_test_split(
        records, test_size=0.20, stratify=labels, random_state=SEED
    )

    rag = RAGEngine()
    rag.load_from_records(index_records)

    # Stratified sample of 15 queries for LLM grounding check
    q_labels = [int(r["attack_label"]) for r in query_records]
    _, llm_queries = train_test_split(
        query_records, test_size=LLM_SAMPLE_SIZE, stratify=q_labels, random_state=SEED
    )
    llm_query_ids = {q["case_id"] for q in llm_queries}

    configs = [
        {"name": "R0_no_retrieval", "top_k": 0},
        {"name": "R1_top3", "top_k": 3},
        {"name": "R2_top5", "top_k": 5},
    ]

    # Pre-encode all 400 query vectors in a single batch for fast P@k & similarity evaluation
    q_texts = [format_features_text(sanitize_json_value(q["input_data"])) for q in query_records]
    q_embs = rag.model.encode(q_texts, batch_size=128, show_progress_bar=False)
    q_embs = np.asarray(q_embs, dtype=np.float32)
    q_norms = np.linalg.norm(q_embs, axis=1, keepdims=True)
    q_norms[q_norms <= 1e-12] = 1.0
    q_units = q_embs / q_norms
    sim_matrix = q_units @ rag.embedding_matrix.T  # shape (400, 1600)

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
                mean_sim = 0.0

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

        grounded_pass = sum(1 for g in grounding_checks if g["is_grounded"])
        results.append({
            "config": cfg["name"],
            "top_k": k,
            "num_retrieval_queries": len(query_records),
            "precision_at_k": float(np.mean(precisions)) if precisions else None,
            "mean_similarity": float(np.mean(sims)) if sims else None,
            "num_llm_queries": len(grounding_checks),
            "llm_available_rate": float(llm_available / len(grounding_checks)) if grounding_checks else 0.0,
            "grounding_pass_rate": float(grounded_pass / len(grounding_checks)) if grounding_checks else 0.0,
            "grounding_samples": grounding_checks,
        })

        print(
            f"{cfg['name']:16s} | P@k={results[-1]['precision_at_k']} | mean_sim={results[-1]['mean_similarity']} | "
            f"llm_avail={results[-1]['llm_available_rate']:.2f} | grounded={results[-1]['grounding_pass_rate']:.2f}",
            flush=True,
        )

    payload = {
        "seed": SEED,
        "embedding_model": "all-MiniLM-L6-v2",
        "index_corpus_size": len(index_records),
        "heldout_query_size": len(query_records),
        "llm_sample_size": len(llm_queries),
        "results": results,
    }
    with open(ARTIFACT_PATH, "w") as f:
        json.dump(payload, f, indent=2)

    for r in results:
        print(
            f"{r['config']:16s} | P@k={r['precision_at_k']} | mean_sim={r['mean_similarity']} | "
            f"llm_avail={r['llm_available_rate']:.2f} | grounded={r['grounding_pass_rate']:.2f}"
        )


if __name__ == "__main__":
    main()
