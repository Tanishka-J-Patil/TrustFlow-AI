import pandas as pd
import json
import math
import os
import datetime
from dotenv import load_dotenv
from pymongo import MongoClient
from sentence_transformers import SentenceTransformer

load_dotenv()

DATA_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "trustflow_cybersecurity_event_dataset_2000_full.csv")

def generate_text_representation(row):
    # e.g. "failed_login_count: X, unique_ports_contacted: Y, protocol_type: Z, ..."
    features = [
        f"network_bytes: {row['network_bytes']}",
        f"connection_duration_sec: {row['connection_duration_sec']}",
        f"failed_login_count: {row['failed_login_count']}",
        f"unique_ports_contacted: {row['unique_ports_contacted']}",
        f"outbound_connections: {row['outbound_connections']}",
        f"unusual_login_hour: {row['unusual_login_hour']}",
        f"payload_size_kb: {row['payload_size_kb']}",
        f"reputation_score: {row['reputation_score']}",
        f"previous_incidents: {row['previous_incidents']}",
        f"connection_frequency: {row['connection_frequency']}",
        f"protocol_type: {row['protocol_type']}",
        f"is_foreign_location: {row['is_foreign_location']}"
    ]
    return ", ".join(features)

def populate_database():
    mongo_uri = os.getenv("MONGO_URI")
    if not mongo_uri:
        print("No MONGO_URI in .env")
        return
        
    client = MongoClient(mongo_uri)
    db = client.trustflow
    
    print("Loading data...")
    df = pd.read_csv(DATA_FILE)
    df.drop_duplicates(inplace=True)
    df.drop_duplicates(subset=['event_id'], keep='first', inplace=True)
    
    print("Loading embedding model (all-MiniLM-L6-v2)...")
    model = SentenceTransformer('all-MiniLM-L6-v2')
    
    # Check existing cases
    existing_count = db.historical_cases.count_documents({})
    if existing_count > 0:
        print(f"Database already has {existing_count} cases. Skipping population.")
        # But we might want to clear and re-populate for development
        # db.historical_cases.delete_many({})
        return
        
    print(f"Processing {len(df)} rows to generate embeddings...")
    docs = []
    
    texts = df.apply(generate_text_representation, axis=1).tolist()
    
    # Compute embeddings in batches
    print("Computing embeddings...")
    embeddings = model.encode(texts, batch_size=128, show_progress_bar=True)
    
    print("Preparing documents for MongoDB...")
    for idx, row in df.iterrows():
        raw_input = row.drop(['event_id', 'attack_label']).to_dict()
        clean_input = {
            k: (None if isinstance(v, float) and (math.isnan(v) or math.isinf(v)) else v)
            for k, v in raw_input.items()
        }
        doc = {
            "case_id": row['event_id'],
            "input_data": clean_input,
            "attack_label": int(row['attack_label']),
            "embedding": [float(x) for x in embeddings[idx]],
            "human_decision": "Attack" if row['attack_label'] == 1 else "Normal",
            "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat().replace("+00:00", "Z")
        }
        docs.append(doc)
        
    print("Inserting into MongoDB...")
    if docs:
        db.historical_cases.insert_many(docs)
        
    print("Done!")

if __name__ == "__main__":
    populate_database()
