
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

interactions = pd.read_csv(ROOT / "data" / "interactions.csv")
features = pd.read_csv(ROOT / "results" / "ranking_features.csv")

print("\n========== DATASET SUMMARY ==========")
print("Impressions:", len(interactions))
print("Queries:", interactions["query_id"].nunique())
print("Unique documents:", interactions["doc_id"].nunique())
print("Click rate:", round(interactions["clicked"].mean(), 4))
print(
    "Explicit feedback coverage:",
    round(interactions["explicit_feedback"].mean(), 4)
)

print("\n========== CLICKS BY POSITION ==========")
position_summary = interactions.groupby("position").agg(
    impressions=("clicked", "size"),
    clicks=("clicked", "sum"),
    click_rate=("clicked", "mean"),
    avg_exam_probability=("simulated_exam_prob", "mean")
)

print(position_summary.round(4).to_string())

print("\n========== EXPLICIT RELEVANCE ==========")
print(
    interactions["explicit_relevance"]
    .value_counts(dropna=False)
    .sort_index()
    .to_string()
)

print("\n========== DWELL TIME ==========")
print(
    interactions.groupby("clicked")["dwell_seconds"]
    .describe()
    .round(2)
    .to_string()
)

print("\n========== FEATURE JOIN COVERAGE ==========")

joined = interactions.merge(
    features[["query_id", "doc_id"]],
    on=["query_id", "doc_id"],
    how="left",
    indicator=True
)

matched = (joined["_merge"] == "both").sum()

print("Matched interaction rows:", matched)
print("Unmatched interaction rows:", len(joined) - matched)
print("Match percentage:", round(matched / len(joined) * 100, 2))

print("\n========== INTERACTION LABEL CHECK ==========")
print(
    pd.crosstab(
        interactions["clicked"],
        interactions["explicit_feedback"],
        margins=True
    )
)
