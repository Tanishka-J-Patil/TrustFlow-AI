"""Train-only RAG seed builder and automatic MongoDB seeder for UNSW-NB15."""

from __future__ import annotations

import datetime
import json
import os
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.model_selection import train_test_split

from trustflow.rag import format_features_text, load_embedding_model, sanitize_json_value
from trustflow.schemas import UNSW_REDUCED_COLS

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
UNSW_TRAIN_CSV = os.path.join(ROOT_DIR, "data", "unsw_nb15", "splits", "train.csv")
CACHE_DIR = os.path.join(ROOT_DIR, "artifacts", "rag_cache")
SEED = 42
UNSW_RAG_SIZE = 2000


def _utc_now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat().replace("+00:00", "Z")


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
    """Precompute UNSW-NB15 train-only embeddings into artifacts/rag_cache/."""
    os.makedirs(CACHE_DIR, exist_ok=True)
    cache_path = os.path.join(CACHE_DIR, "unsw_train_seed.npz")
    if (force or not os.path.exists(cache_path)) and os.path.exists(UNSW_TRAIN_CSV):
        emb_model = model if model is not None else load_embedding_model("all-MiniLM-L6-v2")
        unsw_df = get_unsw_train_dataframe()
        texts = [
            format_features_text(sanitize_json_value({c: row[c] for c in UNSW_REDUCED_COLS}))
            for _, row in unsw_df.iterrows()
        ]
        embs = emb_model.encode(texts, batch_size=256, show_progress_bar=False).astype(np.float32)
        records_meta = [
            {
                "case_id": f"UNSW_TR_{int(row['orig_train_idx']):05d}",
                "dataset": "unsw_nb15",
                "input_data": sanitize_json_value({c: row[c] for c in UNSW_REDUCED_COLS}),
                "attack_label": int(row["label"]),
                "human_decision": "Attack" if int(row["label"]) == 1 else "Normal",
            }
            for _, row in unsw_df.iterrows()
        ]
        np.savez_compressed(
            cache_path,
            embeddings=embs,
            metadata_json=np.array(json.dumps(records_meta)),
        )
    return {"unsw_nb15": cache_path}


def load_seed_records(
    dataset: str = "unsw_nb15",
    model: Optional[SentenceTransformer] = None,
) -> List[Dict[str, Any]]:
    """Load UNSW-NB15 train-only seed docs (using cache if built, else encoding on demand)."""
    if dataset != "unsw_nb15":
        return []
    paths = build_seed_cache(model=model, force=False)
    cache_path = paths["unsw_nb15"]
    if not os.path.exists(cache_path):
        return []
    data = np.load(cache_path, allow_pickle=False)
    embeddings = data["embeddings"]
    meta_list = json.loads(str(data["metadata_json"].item()))
    now_iso = _utc_now_iso()
    return [
        {
            **meta,
            "embedding": [float(x) for x in embeddings[idx]],
            "created_at": now_iso,
        }
        for idx, meta in enumerate(meta_list)
    ]


def seed_historical_cases(
    db: Any,
    model: Optional[SentenceTransformer] = None,
    force_reseed: bool = False,
) -> Dict[str, int]:
    """Automatically seed UNSW-NB15 train-only historical_cases in MongoDB."""
    coll = db.historical_cases
    coll.create_index([("dataset", 1), ("case_id", 1)])

    # Remove any legacy untagged or synthetic demo docs
    coll.delete_many({"dataset": {"$ne": "unsw_nb15"}})

    if force_reseed:
        coll.delete_many({})

    existing = coll.count_documents({"dataset": "unsw_nb15"})
    if existing == 0:
        docs = load_seed_records("unsw_nb15", model=model)
        if docs:
            coll.insert_many(docs)
            return {"unsw_nb15": len(docs)}
        return {"unsw_nb15": 0}
    return {"unsw_nb15": existing}
