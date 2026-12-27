"""Seed MongoDB historical_cases from UNSW-NB15 TRAIN split only (no val/test leakage)."""

from __future__ import annotations

import argparse
import os
import sys

from dotenv import load_dotenv
from pymongo import MongoClient

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from trustflow.rag import load_embedding_model
from trustflow.seeding import build_seed_cache, seed_historical_cases


def main() -> None:
    parser = argparse.ArgumentParser(description="Seed UNSW-NB15 train-only RAG historical cases.")
    parser.add_argument("--build-cache", action="store_true", help="Precompute train-only .npz cache without requiring MongoDB.")
    parser.add_argument("--reseed", action="store_true", help="Clear and re-seed historical_cases in MongoDB.")
    args = parser.parse_args()

    load_dotenv(os.path.join(ROOT_DIR, ".env"))
    model = load_embedding_model("all-MiniLM-L6-v2")
    build_seed_cache(model=model, force=args.reseed)

    if args.build_cache:
        print("UNSW-NB15 RAG train-only seed cache built successfully.")
        return

    mongo_uri = os.getenv("MONGO_URI")
    if not mongo_uri:
        print("No MONGO_URI in environment; built local cache only.")
        return

    client = MongoClient(mongo_uri)
    try:
        db = client.trustflow
        counts = seed_historical_cases(db, model=model, force_reseed=args.reseed)
        print("Seeded historical_cases counts (UNSW train-only):", counts)
    finally:
        client.close()


if __name__ == "__main__":
    main()
