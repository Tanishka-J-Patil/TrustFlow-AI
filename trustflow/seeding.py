"""Train-only RAG seed builder and automatic MongoDB seeder (per dataset)."""

from __future__ import annotations

import datetime
import json
import os
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.model_selection import train_test_split

from trustflow.preprocessing import DEMO_FEATURE_COLS
from trustflow.rag import format_features_text, load_embedding_model, sanitize_json_value
from trustflow.schemas import UNSW_REDUCED_COLS

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEMO_CSV = os.path.join(ROOT_DIR, "trustflow_cybersecurity_event_dataset_2000_full.csv")
UNSW_TRAIN_CSV = os.path.join(ROOT_DIR, "data", "unsw_nb15", "splits", "train.csv")
CACHE_DIR = os.path.join(ROOT_DIR, "artifacts", "rag_cache")
SEED = 42
UNSW_RAG_SIZE = 2000


def _utc_now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat().replace("+00:00", "Z")


def get_demo_train_dataframe() -> pd.DataFrame:
    """Return strictly the 70% stratified TRAIN split matching ml_pipeline.py."""
    df = pd.read_csv(DEMO_CSV)
    df = df.drop_duplicates().drop_duplicates(subset=["event_id"], keep="first").reset_index(drop=True)
    train_df, _ = train_test_split(
        df, test_size=0.30, stratify=df["attack_label"], random_state=SEED
    )
    return train_df.reset_index(drop=True)


def get_unsw_train_dataframe(max_rows: int = UNSW_RAG_SIZE) -> pd.DataFrame:
    """Return stratified sample strictly from data/unsw_nb15/splits/train.csv."""
    df = pd.read_csv(UNSW_TRAIN_CSV).reset_index(drop=True)
    df["orig_train_idx"] = df.index
    if len(df) > max_rows:
        df_sub, _ = train_test_split(
            df, train_size=max_rows, stratify=df["label"], random_state=SEED
        )
        return df_sub.reset_index(drop=True)
    return df


def build_seed_cache(
    model: Optional[SentenceTransformer] = None,
    force: bool = False,
) -> Dict[str, str]:
    """Precompute train-only embeddings for demo and unsw_nb15 into artifacts/rag_cache/."""
    os.makedirs(CACHE_DIR, exist_ok=True)
    paths = {
        "demo": os.path.join(CACHE_DIR, "demo_train_seed.npz"),
        "unsw_nb15": os.path.join(CACHE_DIR, "unsw_train_seed.npz"),
    }
    need_demo = force or not os.path.exists(paths["demo"])
    need_unsw = force or (os.path.exists(UNSW_TRAIN_CSV) and not os.path.exists(paths["unsw_nb15"]))
    if not (need_demo or need_unsw):
        return paths

    emb_model = model if model is not None else load_embedding_model("all-MiniLM-L6-v2")

    if need_demo and os.path.exists(DEMO_CSV):
        demo_df = get_demo_train_dataframe()
        texts = [
            format_features_text(sanitize_json_value({c: row[c] for c in DEMO_FEATURE_COLS}))
            for _, row in demo_df.iterrows()
        ]
        embs = emb_model.encode(texts, batch_size=256, show_progress_bar=False).astype(np.float32)
        records_meta = []
        for _, row in demo_df.iterrows():
            records_meta.append({
                "case_id": str(row["event_id"]),
                "dataset": "demo",
                "input_data": sanitize_json_value({c: row[c] for c in DEMO_FEATURE_COLS}),
                "attack_label": int(row["attack_label"]),
                "human_decision": "Attack" if int(row["attack_label"]) == 1 else "Normal",
            })
        np.savez_compressed(
            paths["demo"],
            embeddings=embs,
            metadata_json=np.array(json.dumps(records_meta)),
        )

    if need_unsw and os.path.exists(UNSW_TRAIN_CSV):
        unsw_df = get_unsw_train_dataframe()
        texts = [
            format_features_text(sanitize_json_value({c: row[c] for c in UNSW_REDUCED_COLS}))
            for _, row in unsw_df.iterrows()
        ]
        embs = emb_model.encode(texts, batch_size=256, show_progress_bar=False).astype(np.float32)
        records_meta = []
        for _, row in unsw_df.iterrows():
            records_meta.append({
                "case_id": f"UNSW_TR_{int(row['orig_train_idx']):05d}",
                "dataset": "unsw_nb15",
                "input_data": sanitize_json_value({c: row[c] for c in UNSW_REDUCED_COLS}),
                "attack_label": int(row["label"]),
                "human_decision": "Attack" if int(row["label"]) == 1 else "Normal",
            })
        np.savez_compressed(
            paths["unsw_nb15"],
            embeddings=embs,
            metadata_json=np.array(json.dumps(records_meta)),
        )

    return paths


def load_seed_records(
    dataset: str,
    model: Optional[SentenceTransformer] = None,
) -> List[Dict[str, Any]]:
    """Load train-only seed docs for a dataset (using cache if built, else encoding on demand)."""
    paths = build_seed_cache(model=model, force=False)
    cache_path = paths.get(dataset)
    if not cache_path or not os.path.exists(cache_path):
        return []
    data = np.load(cache_path, allow_pickle=False)
    embeddings = data["embeddings"]
    meta_list = json.loads(str(data["metadata_json"].item()))
    now_iso = _utc_now_iso()
    docs = []
    for idx, meta in enumerate(meta_list):
        docs.append({
            **meta,
            "embedding": [float(x) for x in embeddings[idx]],
            "created_at": now_iso,
        })
    return docs


def seed_historical_cases(
    db: Any,
    model: Optional[SentenceTransformer] = None,
    force_reseed: bool = False,
) -> Dict[str, int]:
    """Automatically seed separate train-only historical_cases per dataset in MongoDB."""
    coll = db.historical_cases
    coll.create_index([("dataset", 1), ("case_id", 1)])

    # Remove legacy untagged docs (which mixed splits before dataset separation)
    coll.delete_many({"dataset": {"$exists": False}})

    if force_reseed:
        coll.delete_many({})

    counts: Dict[str, int] = {}
    for ds in ("unsw_nb15", "demo"):
        existing = coll.count_documents({"dataset": ds})
        if existing == 0:
            docs = load_seed_records(ds, model=model)
            if docs:
                coll.insert_many(docs)
                counts[ds] = len(docs)
            else:
                counts[ds] = 0
        else:
            counts[ds] = existing
    return counts
