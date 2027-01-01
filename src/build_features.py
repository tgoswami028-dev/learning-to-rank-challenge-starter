
from pathlib import Path
import re

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"

SEED = 42


def tokenize(text):
    return re.findall(r"[a-z0-9]+", str(text).lower())


def overlap_ratio(query_tokens, document_tokens):
    if not query_tokens:
        return 0.0

    return len(set(query_tokens) & set(document_tokens)) / len(set(query_tokens))


def get_relevance(same_topic, overlap):
    """
    Synthetic benchmark relevance:
    3 = same topic and strong lexical overlap
    2 = same topic and weaker lexical overlap
    1 = different topic but strong lexical overlap
    0 = different topic and weak lexical overlap
    """
    if same_topic:
        return 3 if overlap >= 0.5 else 2

    return 1 if overlap >= 0.5 else 0


def main():
    print("Loading datasets...")

    documents = pd.read_csv(DATA_DIR / "documents.csv")
    queries = pd.read_csv(DATA_DIR / "queries.csv")
    candidates = pd.read_csv(RESULTS_DIR / "bm25_candidates.csv")

    print(f"Documents: {len(documents):,}")
    print(f"Queries: {len(queries):,}")
    print(f"Candidates: {len(candidates):,}")

    # Lookup tables.
    document_lookup = documents.set_index("doc_id").to_dict("index")
    query_lookup = queries.set_index("query_id").to_dict("index")

    feature_rows = []

    print("\nEngineering ranking features and synthetic labels...")

    for candidate in candidates.itertuples(index=False):
        query_row = query_lookup[candidate.query_id]
        document_row = document_lookup[candidate.doc_id]

        query_text = str(query_row["query"])
        title = str(document_row["title"])
        body = str(document_row["body"])

        query_tokens = tokenize(query_text)
        title_tokens = tokenize(title)
        body_tokens = tokenize(body)
        full_tokens = title_tokens + body_tokens

        title_overlap = overlap_ratio(query_tokens, title_tokens)
        body_overlap = overlap_ratio(query_tokens, body_tokens)
        full_overlap = overlap_ratio(query_tokens, full_tokens)

        same_topic = int(
            query_row["topic"] == document_row["topic"]
        )

        relevance = get_relevance(
            same_topic=same_topic,
            overlap=full_overlap
        )

        # Features available to the ranking model.
        # Topic metadata and candidate_source are deliberately excluded.
        feature_rows.append({
            "query_id": candidate.query_id,
            "doc_id": candidate.doc_id,
            "bm25_score": float(candidate.bm25_score),
            "query_doc_overlap": full_overlap,
            "title_overlap": title_overlap,
            "body_overlap": body_overlap,
            "document_length": len(full_tokens),
            "title_length": len(title_tokens),
            "query_length": len(query_tokens),
            "exact_match": int(
                bool(query_tokens)
                and set(query_tokens).issubset(set(full_tokens))
            ),
            "title_exact_match": int(
                bool(query_tokens)
                and set(query_tokens).issubset(set(title_tokens))
            ),
            "relevance": relevance
        })

    data = pd.DataFrame(feature_rows)

    # Split by query, never by individual candidate row.
    unique_queries = data["query_id"].drop_duplicates().to_numpy()

    rng = np.random.default_rng(SEED)
    rng.shuffle(unique_queries)

    train_end = int(len(unique_queries) * 0.70)
    validation_end = int(len(unique_queries) * 0.85)

    train_queries = set(unique_queries[:train_end])
    validation_queries = set(
        unique_queries[train_end:validation_end]
    )
    test_queries = set(unique_queries[validation_end:])

    data["split"] = data["query_id"].map(
        lambda q: (
            "train" if q in train_queries
            else "validation" if q in validation_queries
            else "test"
        )
    )

    # Save complete dataset and separate splits.
    RESULTS_DIR.mkdir(exist_ok=True)

    data.to_csv(RESULTS_DIR / "ranking_features.csv", index=False)

    for split in ["train", "validation", "test"]:
        split_data = data[data["split"] == split].copy()
        split_data.to_csv(
            RESULTS_DIR / f"{split}_features.csv",
            index=False
        )

    print("\nRelevance distribution:")
    print(data["relevance"].value_counts().sort_index())

    print("\nRelevance proportions:")
    print(
        data["relevance"]
        .value_counts(normalize=True)
        .sort_index()
        .round(4)
    )

    print("\nCandidate feature summary:")
    print(
        data.drop(
            columns=["query_id", "doc_id", "relevance", "split"]
        ).describe().round(3)
    )

    print("\nSplit summary:")
    for split in ["train", "validation", "test"]:
        split_data = data[data["split"] == split]
        print(
            f"{split.capitalize()}: "
            f"{split_data['query_id'].nunique()} queries, "
            f"{len(split_data)} rows"
        )

    print("\nSaved:")
    print("- results/ranking_features.csv")
    print("- results/train_features.csv")
    print("- results/validation_features.csv")
    print("- results/test_features.csv")


if __name__ == "__main__":
    main()
