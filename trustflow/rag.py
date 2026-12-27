"""Precomputed-matrix semantic RAG engine and grounded LLM explanation helpers."""

from __future__ import annotations

import json
import math
import os
import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sentence_transformers import SentenceTransformer

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None

try:
    from anthropic import Anthropic
except ImportError:
    Anthropic = None


def sanitize_json_value(value: Any) -> Any:
    """Recursively convert NaN/Inf and numpy scalars into JSON-safe Python values."""
    if isinstance(value, dict):
        return {k: sanitize_json_value(v) for k, v in value.items()}
    if isinstance(value, list):
        return [sanitize_json_value(v) for v in value]
    if isinstance(value, (float, np.floating)):
        f = float(value)
        return None if (math.isnan(f) or math.isinf(f)) else f
    if isinstance(value, np.integer):
        return int(value)
    return value


def format_features_text(features_dict: Dict[str, Any]) -> str:
    return ", ".join(f"{k}: {v}" for k, v in features_dict.items())


def load_embedding_model(model_name: str = "all-MiniLM-L6-v2") -> SentenceTransformer:
    try:
        return SentenceTransformer(model_name, local_files_only=True)
    except Exception:
        return SentenceTransformer(model_name)


class RAGEngine:
    """Loads historical case embeddings for a single dataset into a normalized NumPy matrix."""

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        model: Optional[SentenceTransformer] = None,
        dataset: Optional[str] = None,
    ) -> None:
        self.model = model if model is not None else load_embedding_model(model_name)
        self.dataset = dataset
        self.embedding_matrix: Optional[np.ndarray] = None  # shape (N, D), L2-normalized
        self.metadata: List[Dict[str, Any]] = []

    def load_from_records(self, records: List[Dict[str, Any]]) -> int:
        """Build the L2-normalized embedding matrix from iterable DB/dataset docs."""
        if not records:
            self.embedding_matrix = None
            self.metadata = []
            return 0

        embs = []
        meta = []
        target_ds = getattr(self, "dataset", None)
        for rec in records:
            rec_ds = rec.get("dataset")
            if target_ds is not None and rec_ds is not None and rec_ds != target_ds:
                continue
            emb = np.asarray(rec["embedding"], dtype=np.float32)
            norm = float(np.linalg.norm(emb))
            if norm <= 1e-12:
                continue
            embs.append(emb / norm)
            meta.append({
                "case_id": rec.get("case_id"),
                "dataset": rec_ds or target_ds,
                "features": sanitize_json_value(rec.get("input_data") or rec.get("features") or {}),
                "attack_label": rec.get("attack_label"),
                "human_decision": rec.get("human_decision"),
            })

        if not embs:
            self.embedding_matrix = None
            self.metadata = []
            return 0

        self.embedding_matrix = np.vstack(embs).astype(np.float32)
        self.metadata = meta
        return len(self.metadata)

    def load_from_collection(self, collection: Any, dataset: Optional[str] = None) -> int:
        ds = dataset if dataset is not None else self.dataset
        query: Dict[str, Any] = {"dataset": ds} if ds is not None else {}
        docs = list(
            collection.find(
                query,
                {
                    "_id": 0,
                    "case_id": 1,
                    "dataset": 1,
                    "input_data": 1,
                    "attack_label": 1,
                    "human_decision": 1,
                    "embedding": 1,
                },
            )
        )
        return self.load_from_records(docs)

    def retrieve(
        self,
        query_features: Dict[str, Any],
        top_k: int = 5,
    ) -> Tuple[List[Dict[str, Any]], float]:
        """Return (top_k_cases, mean_similarity) via a single NumPy dot product."""
        if top_k <= 0 or self.embedding_matrix is None or len(self.metadata) == 0:
            return [], 0.0

        text = format_features_text(query_features)
        q_emb = np.asarray(self.model.encode([text])[0], dtype=np.float32)
        q_norm = float(np.linalg.norm(q_emb))
        if q_norm <= 1e-12:
            return [], 0.0
        q_unit = q_emb / q_norm

        sims = self.embedding_matrix @ q_unit
        k = min(top_k, len(self.metadata))
        top_idx = np.argsort(-sims)[:k]

        results = []
        for idx in top_idx:
            meta = self.metadata[int(idx)]
            results.append({
                "case_id": meta["case_id"],
                "dataset": meta["dataset"],
                "features": meta["features"],
                "attack_label": meta["attack_label"],
                "human_decision": meta["human_decision"],
                "similarity": float(sims[int(idx)]),
            })

        mean_sim = float(np.mean([r["similarity"] for r in results])) if results else 0.0
        return results, mean_sim


def generate_grounded_explanation(
    prediction: str,
    evidence: List[Dict[str, Any]],
    query_features: Optional[Dict[str, Any]] = None,
    attack_probability: Optional[float] = None,
) -> Tuple[str, str]:
    """Generate a grounded LLM explanation, returning (explanation_text, status).

    status is 'available' or 'unavailable'. Never raises on LLM failure.
    """
    evidence_payload = [
        {
            "case_id": e.get("case_id"),
            "attack_label": e.get("attack_label"),
            "human_decision": e.get("human_decision"),
            "similarity": round(float(e.get("similarity", 0.0)), 4),
            "features": e.get("features", {}),
        }
        for e in evidence
    ]

    prob_str = f" (calibrated attack probability={attack_probability:.4f}). " if attack_probability is not None else ". "
    feat_str = f"Query features: {json.dumps(sanitize_json_value(query_features))}. " if query_features else ""

    if evidence_payload:
        prompt = (
            f"An event was classified as '{prediction}'{prob_str}"
            f"{feat_str}"
            f"Retrieved similar historical cases (with feature values): {json.dumps(evidence_payload)}. "
            "Explain concisely in 2-4 sentences using ONLY the provided evidence and feature values. "
            "Cite exact case_ids, labels, feature values, or similarity scores only if they appear in the retrieved cases above. "
            "Do not invent any case IDs, labels, or scores."
        )
    else:
        prompt = (
            f"An event was classified as '{prediction}'{prob_str}"
            f"{feat_str}"
            "No historical cases were retrieved. Explain concisely in 2-4 sentences using ONLY the query features and probability above, "
            "and explicitly state that no historical case IDs were retrieved. Do not invent any case IDs or scores."
        )

    system_msg = (
        "You are a cybersecurity triage assistant. Explain classifications strictly from the provided JSON evidence. "
        "Never fabricate case IDs, labels, or similarity scores."
    )

    try:
        if os.getenv("GROQ_API_KEY") and OpenAI:
            client = OpenAI(api_key=os.getenv("GROQ_API_KEY"), base_url="https://api.groq.com/openai/v1", timeout=20.0)
            groq_models = [os.getenv("GROQ_MODEL", "openai/gpt-oss-20b"), "openai/gpt-oss-120b"]
            last_exc: Optional[Exception] = None
            for idx_m, model_id in enumerate(dict.fromkeys(groq_models)):
                try:
                    response = client.chat.completions.create(
                        model=model_id,
                        messages=[
                            {"role": "system", "content": system_msg},
                            {"role": "user", "content": prompt},
                        ],
                        max_tokens=2000,
                        temperature=0,
                        reasoning_effort="low",
                    )
                    content = (response.choices[0].message.content or "").strip()
                    if content:
                        return content, "available"
                    return "Explanation unavailable: LLM returned an empty response.", "unavailable"
                except Exception as exc:
                    last_exc = exc
                    if "RateLimitError" in type(exc).__name__ and idx_m + 1 < len(groq_models):
                        continue
                    raise
            if last_exc is not None:
                raise last_exc
        if os.getenv("OPENAI_API_KEY") and OpenAI:
            client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"), timeout=20.0)
            response = client.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[
                    {"role": "system", "content": system_msg},
                    {"role": "user", "content": prompt},
                ],
                max_tokens=250,
                temperature=0,
            )
            content = (response.choices[0].message.content or "").strip()
            if content:
                return content, "available"
            return "Explanation unavailable: LLM returned an empty response.", "unavailable"
        if os.getenv("ANTHROPIC_API_KEY") and Anthropic:
            client = Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"), timeout=20.0)
            response = client.messages.create(
                model="claude-3-haiku-20240307",
                max_tokens=250,
                temperature=0,
                system=system_msg,
                messages=[{"role": "user", "content": prompt}],
            )
            content = (response.content[0].text or "").strip() if response.content else ""
            if content:
                return content, "available"
            return "Explanation unavailable: LLM returned an empty response.", "unavailable"
        return "Explanation unavailable: No LLM API key configured.", "unavailable"
    except Exception as exc:
        return f"Explanation unavailable: {type(exc).__name__}", "unavailable"


_CASE_ID_RE = re.compile(r"\b(?:UNSW_TR_\d+|CASE_[A-Za-z0-9]+)\b")
_SCORE_RE = re.compile(r"(?:similarity(?:\s+score)?(?:\s+of|\s*[:=])?\s*)(0\.\d+|\d{1,3}(?:\.\d+)?%)", re.IGNORECASE)
_LABEL_RE = re.compile(r"\b(Attack|Normal)\b")


def check_explanation_grounding(
    explanation: str,
    retrieved_cases: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Rule-based grounding verification against retrieved case IDs, labels, and similarity scores."""
    allowed_ids = {str(c.get("case_id")) for c in retrieved_cases if c.get("case_id")}
    allowed_labels = {str(c.get("human_decision")) for c in retrieved_cases if c.get("human_decision")}
    allowed_sims = [float(c.get("similarity", 0.0)) for c in retrieved_cases]

    cited_ids = _CASE_ID_RE.findall(explanation or "")
    ungrounded_ids = [cid for cid in cited_ids if cid not in allowed_ids]

    cited_scores = _SCORE_RE.findall(explanation or "")
    ungrounded_scores: List[str] = []
    for raw_s in cited_scores:
        if raw_s.endswith("%"):
            val = float(raw_s[:-1]) / 100.0
        else:
            val = float(raw_s)
        if not any(abs(val - s) <= 0.015 for s in allowed_sims):
            ungrounded_scores.append(raw_s)

    cited_labels = _LABEL_RE.findall(explanation or "")
    ungrounded_labels = []
    if retrieved_cases:
        for lbl in set(cited_labels):
            if lbl not in allowed_labels and lbl != "Uncertain":
                if re.search(rf"(?:similar|retrieved|case|labeled|classified as)\s+\*?\*?{lbl}", explanation, re.IGNORECASE):
                    ungrounded_labels.append(lbl)

    is_grounded = (len(ungrounded_ids) == 0) and (len(ungrounded_scores) == 0) and (len(ungrounded_labels) == 0)
    return {
        "cited_case_ids": cited_ids,
        "ungrounded_case_ids": ungrounded_ids,
        "cited_scores": cited_scores,
        "ungrounded_scores": ungrounded_scores,
        "ungrounded_labels": ungrounded_labels,
        "is_grounded": is_grounded,
    }
