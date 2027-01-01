
"""BM25 retrieval baseline for the Learning-to-Rank challenge."""

from pathlib import Path
import re

import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"

TOP_K = 100


def tokenize(text):
    """Convert text into lowercase word tokens."""
    return re.findall(r"[a-z0-9]+", str(text).lower())


def dcg(relevances):
    discounts = np.log2(np.arange(2, len(relevances) + 2))
    gains = np.power(2, np.asarray(relevances)) - 1
    return np.sum(gains / discounts)


def evaluate(results, documents, queries):

    doc_topics = documents.set_index("doc_id")["topic"].to_dict()
    query_topics = queries.set_index("query_id")["topic"].to_dict()

    recalls = {k: [] for k in [10, 100]}
    ndcg_scores = []
    reciprocal_ranks = []

    for query_id, group in results.groupby("query_id"):

        relevant_topic = query_topics[query_id]

        # Binary relevance based on known synthetic topic labels.
        retrieved_relevance = [
            int(doc_topics[doc_id] == relevant_topic)
            for doc_id in group.sort_values("rank")["doc_id"]
        ]

        total_relevant = sum(
            1 for topic in doc_topics.values()
            if topic == relevant_topic
        )

        for k in recalls:
            hits = sum(retrieved_relevance[:k])
            recalls[k].append(hits / total_relevant)

        # NDCG@10
        actual = retrieved_relevance[:10]
        ideal = sorted(retrieved_relevance, reverse=True)[:10]

        ideal_dcg = dcg(ideal)

        ndcg_scores.append(
            dcg(actual) / ideal_dcg if ideal_dcg > 0 else 0
        )

        # Reciprocal rank
        first_hit = next(
            (i + 1 for i, rel in enumerate(retrieved_relevance) if rel),
            None
        )

        reciprocal_ranks.append(
            1 / first_hit if first_hit else 0
        )

    return {
        "Recall@10": np.mean(recalls[10]),
        "Recall@100": np.mean(recalls[100]),
        "NDCG@10": np.mean(ndcg_scores),
        "MRR": np.mean(reciprocal_ranks)
    }


def main():

    print("Loading datasets...")

    documents = pd.read_csv(DATA_DIR / "documents.csv")
    queries = pd.read_csv(DATA_DIR / "queries.csv")

    print(f"Documents: {len(documents):,}")
    print(f"Queries: {len(queries):,}")

    # Prepare document text.
    documents["text"] = (
        documents["title"].fillna("")
        + " "
        + documents["body"].fillna("")
    )

    # Build BM25 index.
    print("\nBuilding BM25 index...")

    corpus = [
        tokenize(text)
        for text in documents["text"]
    ]

    bm25 = BM25Okapi(corpus)

    print("BM25 index created successfully.")

    # Retrieve candidates.
    results = []

    print("\nRetrieving candidates...")

    for row in queries.itertuples(index=False):

        tokens = tokenize(row.query)

        scores = bm25.get_scores(tokens)

        top_indices = np.argsort(-scores)[:TOP_K]

        for rank, idx in enumerate(top_indices, start=1):

            results.append({
                "query_id": row.query_id,
                "doc_id": documents.iloc[idx]["doc_id"],
                "rank": rank,
                "bm25_score": float(scores[idx])
            })

    candidates = pd.DataFrame(results)

    # Save results.
    RESULTS_DIR.mkdir(exist_ok=True)

    output_path = RESULTS_DIR / "bm25_candidates.csv"

    candidates.to_csv(output_path, index=False)

    # Evaluate retrieval.
    print("\nEvaluating retrieval quality...")

    metrics = evaluate(candidates, documents, queries)

    print("\n========== BM25 BASELINE ==========")

    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")

    print("\n===================================")

    metrics_df = pd.DataFrame(
        list(metrics.items()),
        columns=["metric", "score"]
    )

    metrics_df.to_csv(
        RESULTS_DIR / "bm25_metrics.csv",
        index=False
    )

    print(f"\nTotal candidates: {len(candidates):,}")
    print(f"Results saved to: {output_path}")
    print("Metrics saved to results/bm25_metrics.csv")


if __name__ == "__main__":
    main()
