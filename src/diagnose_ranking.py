
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

data = pd.read_csv(RESULTS / "test_predictions.csv")

def top10_summary(df, score_column):
    rows = []

    for query_id, group in df.groupby("query_id"):
        top10 = group.sort_values(
            score_column, ascending=False
        ).head(10)

        rows.append({
            "query_id": query_id,
            "mean_relevance": top10["relevance"].mean(),
            "grade_0": (top10["relevance"] == 0).sum(),
            "grade_1": (top10["relevance"] == 1).sum(),
            "grade_2": (top10["relevance"] == 2).sum(),
            "grade_3": (top10["relevance"] == 3).sum(),
        })

    return pd.DataFrame(rows)


bm25 = top10_summary(data, "bm25_score")
ranker = top10_summary(data, "lambdarank_score")

print("\n========== BM25 TOP-10 ==========")
print(bm25[["mean_relevance", "grade_0", "grade_1",
            "grade_2", "grade_3"]].mean().round(3))

print("\n========== LIGHTGBM TOP-10 ==========")
print(ranker[["mean_relevance", "grade_0", "grade_1",
              "grade_2", "grade_3"]].mean().round(3))

print("\n========== QUERIES WITH IMPERFECT BM25 TOP-10 ==========")
print(
    "Queries with at least one grade 0 or 1:",
    ((bm25["grade_0"] + bm25["grade_1"]) > 0).sum()
)

print("\n========== PER-QUERY COMPARISON ==========")
comparison = bm25[["query_id", "mean_relevance"]].merge(
    ranker[["query_id", "mean_relevance"]],
    on="query_id",
    suffixes=("_bm25", "_ranker")
)

comparison["difference"] = (
    comparison["mean_relevance_ranker"]
    - comparison["mean_relevance_bm25"]
)

print(comparison["difference"].describe().round(4))
print("\nQueries improved:", (comparison["difference"] > 0).sum())
print("Queries unchanged:", (comparison["difference"] == 0).sum())
print("Queries worsened:", (comparison["difference"] < 0).sum())
