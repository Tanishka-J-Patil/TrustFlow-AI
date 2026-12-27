"""CLI helper to create or promote a TrustFlow AI admin user in MongoDB."""

from __future__ import annotations

import argparse
import os
import sys

from dotenv import load_dotenv
from passlib.context import CryptContext
from pymongo import MongoClient

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
load_dotenv(os.path.join(ROOT_DIR, ".env"))

pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")


def _truncate_password(password: str) -> str:
    return password.encode("utf-8")[:72].decode("utf-8", errors="ignore")


def main() -> None:
    parser = argparse.ArgumentParser(description="Create or promote an admin user.")
    parser.add_argument("--username", required=True)
    parser.add_argument("--password", required=True)
    args = parser.parse_args()

    mongo_uri = os.getenv("MONGO_URI", "mongodb://localhost:27017")
    client = MongoClient(mongo_uri)
    try:
        db = client.trustflow
        hashed = pwd_context.hash(_truncate_password(args.password))
        db.users.update_one(
            {"username": args.username},
            {"$set": {"username": args.username, "hashed_password": hashed, "role": "admin"}},
            upsert=True,
        )
        print(f"Admin user '{args.username}' ensured in MongoDB.")
    finally:
        client.close()


if __name__ == "__main__":
    main()
