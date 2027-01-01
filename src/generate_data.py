"""Generate a reproducible synthetic search corpus and biased click log.

The synthetic data is intentionally small enough for a laptop while preserving
important properties of the target problem: query groups, graded relevance,
position-dependent examination, noisy clicks, and sparse feedback.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

TOPICS = {
    "machine learning": ["machine learning", "supervised learning", "model training", "classification", "prediction"],
    "data engineering": ["data pipeline", "ETL", "warehouse", "stream processing", "data quality"],
    "cloud computing": ["cloud platform", "distributed systems", "Kubernetes", "serverless", "scalability"],
    "cybersecurity": ["network security", "threat detection", "encryption", "vulnerability", "identity access"],
    "analytics": ["business intelligence", "dashboard", "SQL analytics", "reporting", "forecasting"],
    "natural language processing": ["text classification", "language model", "information retrieval", "embeddings", "semantic search"],
}

TEMPLATES = [
    "A practical guide to {a} and {b} for modern teams.",
    "研究 and implementation notes: {a}, {b}, and production systems.",
    "How to improve {a} with reliable {b} workflows.",
    "Benchmarking approaches for {a}; lessons from {b}.",
    "An introduction to {a}, including tools, evaluation, and {b}.",
]


def build_corpus(n_docs: int, n_queries: int, seed: int):
    rng = np.random.default_rng(seed)
    topic_names = list(TOPICS)
    docs = []
    for i in range(n_docs):
        topic = topic_names[i % len(topic_names)] if i < len(topic_names) else rng.choice(topic_names)
        terms = TOPICS[topic]
        a, b = rng.choice(terms, size=2, replace=False)
        title = f"{topic.title()}: {a.title()} and {b.title()}"
        body = " ".join([
            rng.choice(TEMPLATES).format(a=a, b=b),
            f"This document covers {topic}, {a}, {b}, practical methods, evaluation, and deployment.",
            f"Related concepts include {' '.join(rng.choice(terms, size=3, replace=True))}.",
        ])
        docs.append((f"d{i:07d}", title, body, topic))
    doc_df = pd.DataFrame(docs, columns=["doc_id", "title", "body", "topic"])

    queries = []
    for q in range(n_queries):
        topic = rng.choice(topic_names)
        term = rng.choice(TOPICS[topic])
        style = rng.integers(0, 3)
        text = [f"{term}", f"how to use {term}", f"best practices for {term}"][style]
        queries.append((f"q{q:06d}", text, topic))
    query_df = pd.DataFrame(queries, columns=["query_id", "query", "topic"])
    return doc_df, query_df


def create_interactions(doc_df: pd.DataFrame, query_df: pd.DataFrame, n_per_query: int, seed: int):
    rng = np.random.default_rng(seed + 1)
    rows = []
    # Ground-truth relevance is topic match plus a smaller lexical overlap signal.
    for q in query_df.itertuples(index=False):
        candidates = doc_df.sample(min(n_per_query, len(doc_df)), random_state=int(rng.integers(0, 2**31-1)))
        scored = []
        for d in candidates.itertuples(index=False):
            same_topic = int(d.topic == q.topic)
            query_terms = set(q.query.lower().split())
            doc_terms = set((d.title + " " + d.body).lower().split())
            overlap = len(query_terms & doc_terms) / max(1, len(query_terms))
            latent = 2.4 * same_topic + 0.8 * overlap + rng.normal(0, 0.35)
            # Convert latent relevance to graded labels 0..3.
            relevance = int(np.clip(np.floor(latent + 0.5), 0, 3))
            scored.append((d.doc_id, relevance, latent))
        # Simulate an existing ranker with noisy scores and position bias.
        scored.sort(key=lambda x: x[2] + rng.normal(0, 0.9), reverse=True)
        for position, (doc_id, relevance, latent) in enumerate(scored[:10], start=1):
            exam_prob = 1.0 / (position ** 0.65)
            attractiveness = 1 / (1 + np.exp(-(latent - 1.1)))
            click_prob = exam_prob * attractiveness
            clicked = int(rng.random() < click_prob)
            # Sparse explicit feedback: only a small fraction of impressions get labels.
            explicit = int(rng.random() < 0.08)
            dwell = float(max(0, rng.lognormal(mean=2.0 + 0.45 * relevance, sigma=0.55))) if clicked else 0.0
            rows.append((q.query_id, doc_id, position, clicked, explicit, relevance if explicit else np.nan, dwell, exam_prob))
    return pd.DataFrame(rows, columns=["query_id", "doc_id", "position", "clicked", "explicit_feedback", "explicit_relevance", "dwell_seconds", "simulated_exam_prob"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--documents", type=int, default=5000)
    parser.add_argument("--queries", type=int, default=1000)
    parser.add_argument("--candidates-per-query", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=Path("data"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    docs, queries = build_corpus(args.documents, args.queries, args.seed)
    interactions = create_interactions(docs, queries, args.candidates_per_query, args.seed)
    docs.to_csv(args.out / "documents.csv", index=False)
    queries.to_csv(args.out / "queries.csv", index=False)
    interactions.to_csv(args.out / "interactions.csv", index=False)
    print(f"Saved {len(docs):,} documents, {len(queries):,} queries, {len(interactions):,} impressions to {args.out}")
    print(f"Click rate: {interactions.clicked.mean():.3f}; explicit-label coverage: {interactions.explicit_feedback.mean():.3f}")

if __name__ == "__main__":
    main()
