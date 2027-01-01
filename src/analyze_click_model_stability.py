import pandas as pd
from sklearn.metrics import ndcg_score

df = pd.read_csv(
    "results/click_model_test_predictions.csv"
)

judged = df.dropna(
    subset=["explicit_relevance"]
).copy()

judged["explicit_relevance"] = (
    judged["explicit_relevance"].astype(int)
)

score_columns = {
    "BM25": "bm25_ranking_score",
    "Naive click model": "naive_click_score",
    "IPS click model": "ips_click_score",
}

results = []

for query_id, group in judged.groupby("query_id"):

    if len(group) < 2:
        continue

    relevance = group["explicit_relevance"].to_numpy()

    row = {"query_id": query_id}

    for model_name, score_column in score_columns.items():

        row[model_name] = ndcg_score(
            [relevance],
            [group[score_column].to_numpy()],
            k=10
        )

    results.append(row)

comparison = pd.DataFrame(results)

comparison["IPS_vs_BM25"] = (
    comparison["IPS click model"] - comparison["BM25"]
)

comparison["IPS_vs_Naive"] = (
    comparison["IPS click model"]
    - comparison["Naive click model"]
)

print("\n========== QUERY-LEVEL ROBUSTNESS ==========")
print("Evaluated queries:", len(comparison))

for column in ["IPS_vs_BM25", "IPS_vs_Naive"]:

    values = comparison[column]

    print(f"\n{column}")
    print("Improved:", int((values > 1e-10).sum()))
    print("Worsened:", int((values < -1e-10).sum()))
    print("Unchanged:", int((values.abs() <= 1e-10).sum()))
    print("Mean improvement:", round(values.mean(), 6))
    print("Median improvement:", round(values.median(), 6))
    print("Minimum improvement:", round(values.min(), 6))
    print("Maximum improvement:", round(values.max(), 6))

print("\n========== PER-MODEL MEAN NDCG ==========")

for model_name in score_columns:
    print(
        f"{model_name}: "
        f"{comparison[model_name].mean():.6f}"
    )

comparison.to_csv(
    "results/click_model_query_level_comparison.csv",
    index=False
)

print(
    "\nSaved: "
    "results/click_model_query_level_comparison.csv"
)