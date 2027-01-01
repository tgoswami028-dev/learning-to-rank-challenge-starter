
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

data = pd.read_csv(ROOT / "results/ranking_features.csv")
documents = pd.read_csv(ROOT / "data/documents.csv")
queries = pd.read_csv(ROOT / "data/queries.csv")

doc_topics = documents.set_index("doc_id")["topic"]
query_topics = queries.set_index("query_id")["topic"]

data["doc_topic"] = data["doc_id"].map(doc_topics)
data["query_topic"] = data["query_id"].map(query_topics)

data["same_topic"] = (
    data["doc_topic"] == data["query_topic"]
).astype(int)

print("\n========== LABEL DIAGNOSTICS ==========")

print("\nRelevance distribution:")
print(data["relevance"].value_counts(normalize=True).sort_index())

print("\nCandidate topic-match percentage:")
print(data["same_topic"].mean() * 100)

print("\nRelevance by topic match:")
print(pd.crosstab(
    data["same_topic"],
    data["relevance"],
    normalize="index"
).round(4))

print("\nRelevance by query:")
print(data.groupby("query_id")["relevance"].agg(
    ["min", "max", "mean", "nunique"]
).describe().round(3))

print("\nBM25 score by relevance:")
print(data.groupby("relevance")["bm25_score"].describe().round(3))

print("\n=======================================")
