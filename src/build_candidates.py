
from pathlib import Path
import re

import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"

SEED = 42
TOP_BM25 = 40
HARD_NEGATIVES = 30
RANDOM_NEGATIVES = 30
TOTAL_CANDIDATES = TOP_BM25 + HARD_NEGATIVES + RANDOM_NEGATIVES


def tokenize(text):
    """Simple, reproducible lowercase word tokenizer."""
    return re.findall(r"[a-z0-9]+", str(text).lower())


def lexical_overlap(query, document):
    """Fraction of unique query tokens found in the document."""
    query_tokens = set(tokenize(query))
    document_tokens = set(tokenize(document))

    if not query_tokens:
        return 0.0

    return len(query_tokens & document_tokens) / len(query_tokens)


def main():
    RESULTS_DIR.mkdir(exist_ok=True)

    rng = np.random.default_rng(SEED)

    documents = pd.read_csv(DATA_DIR / "documents.csv")
    queries = pd.read_csv(DATA_DIR / "queries.csv")

    documents["text"] = (
        documents["title"].fillna("") + " " +
        documents["body"].fillna("")
    )

    # Build a BM25 index over the complete document collection.
    tokenized_docs = [tokenize(text) for text in documents["text"]]
    bm25 = BM25Okapi(tokenized_docs)

    all_rows = []

    print("Building candidate sets...")

    for query_row in queries.itertuples(index=False):
        query_id = query_row.query_id
        query_text = query_row.query
        query_topic = query_row.topic

        query_tokens = tokenize(query_text)
        scores = bm25.get_scores(query_tokens)

        ranked_indices = np.argsort(scores)[::-1]

        # Group 1: top BM25 candidates.
        bm25_indices = ranked_indices[:TOP_BM25].tolist()

        selected = set(bm25_indices)

        # Group 2: high lexical-overlap documents from other topics.
        wrong_topic_indices = documents.index[
            documents["topic"] != query_topic
        ].tolist()

        wrong_topic_indices = [
            idx for idx in wrong_topic_indices if idx not in selected
        ]

        hard_ranked = sorted(
            wrong_topic_indices,
            key=lambda idx: scores[idx],
            reverse=True
        )

        hard_indices = hard_ranked[:HARD_NEGATIVES]
        selected.update(hard_indices)

        # Group 3: random documents from other topics.
        remaining_wrong = [
            idx for idx in wrong_topic_indices if idx not in selected
        ]

        random_count = min(
            RANDOM_NEGATIVES,
            len(remaining_wrong)
        )

        random_indices = rng.choice(
            remaining_wrong,
            size=random_count,
            replace=False
        ).tolist()

        selected.update(random_indices)

        # Fill any remaining slots with unused documents.
        if len(selected) < TOTAL_CANDIDATES:
            remaining = [
                idx for idx in documents.index if idx not in selected
            ]

            extra_count = TOTAL_CANDIDATES - len(selected)
            extra_indices = rng.choice(
                remaining,
                size=extra_count,
                replace=False
            ).tolist()

            selected.update(extra_indices)

        # Create candidate rows with a BM25 score for every document.
        candidate_indices = (
            bm25_indices + hard_indices + random_indices
        )

        # Add any fill-in candidates.
        candidate_indices += [
            idx for idx in selected
            if idx not in set(candidate_indices)
        ]

        candidate_indices = candidate_indices[:TOTAL_CANDIDATES]

        candidate_rows = []

        for idx in candidate_indices:
            doc = documents.iloc[idx]

            candidate_rows.append({
                "query_id": query_id,
                "doc_id": doc["doc_id"],
                "bm25_score": float(scores[idx]),
                "candidate_source": (
                    "bm25" if idx in bm25_indices
                    else "hard_negative" if idx in hard_indices
                    else "random_negative"
                )
            })

        candidate_rows.sort(
            key=lambda row: row["bm25_score"],
            reverse=True
        )

        for rank, row in enumerate(candidate_rows, start=1):
            row["rank"] = rank
            all_rows.append(row)

    candidates = pd.DataFrame(all_rows)

    output_path = RESULTS_DIR / "bm25_candidates.csv"
    candidates.to_csv(output_path, index=False)

    print("\nCandidate generation complete.")
    print(f"Queries: {candidates['query_id'].nunique():,}")
    print(f"Total candidates: {len(candidates):,}")
    print(
        "Candidates per query:\n",
        candidates.groupby("query_id").size().describe()
    )
    print("\nCandidate source distribution:")
    print(candidates["candidate_source"].value_counts())

    print("\nDuplicate query-document pairs:",
          candidates.duplicated(["query_id", "doc_id"]).sum())

    print(f"\nSaved to: {output_path}")


if __name__ == "__main__":
    main()
