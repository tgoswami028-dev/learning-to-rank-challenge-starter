
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PREDICTIONS_FILE = ROOT / "results" / "click_model_test_predictions.csv"
COMPARISON_FILE = ROOT / "results" / "click_model_query_level_comparison.csv"


def inspect_query(query_id, predictions):
    group = predictions[predictions["query_id"] == query_id].copy()

    judged = group.dropna(subset=["explicit_relevance"])

    if len(judged) < 2:
        print(f"\n{query_id}: skipped — fewer than 2 judged documents.")
        return

    group["BM25_rank"] = (
        group["bm25_ranking_score"]
        .rank(method="min", ascending=False)
    )
    group["Naive_rank"] = (
        group["naive_click_score"]
        .rank(method="min", ascending=False)
    )
    group["IPS_rank"] = (
        group["ips_click_score"]
        .rank(method="min", ascending=False)
    )

    print("\n" + "=" * 75)
    print(f"QUERY: {query_id}")
    print(f"Total documents: {len(group)}")
    print(f"Judged documents: {len(judged)}")

    print("\nRelevance distribution:")
    print(judged["explicit_relevance"].value_counts().sort_index())

    columns = [
        "doc_id",
        "explicit_relevance",
        "clicked",
        "position",
        "BM25_rank",
        "Naive_rank",
        "IPS_rank",
    ]

    display = group[columns].sort_values(
        "IPS_rank", ascending=True
    )

    print("\nDocument ranking comparison (ordered by IPS rank):")
    print(display.to_string(index=False))


def main():
    predictions = pd.read_csv(PREDICTIONS_FILE)
    comparison = pd.read_csv(COMPARISON_FILE)

    # Identify changes using the saved query-level evaluation.
    improved_bm25 = comparison[
        comparison["IPS_vs_BM25"] > 1e-9
    ]["query_id"].tolist()

    worsened_bm25 = comparison[
        comparison["IPS_vs_BM25"] < -1e-9
    ]["query_id"].tolist()

    improved_naive = comparison[
        comparison["IPS_vs_Naive"] > 1e-9
    ]["query_id"].tolist()

    worsened_naive = comparison[
        comparison["IPS_vs_Naive"] < -1e-9
    ]["query_id"].tolist()

    print("\n========== IPS VS BM25 ==========")
    print("Improved:", improved_bm25)
    print("Worsened:", worsened_bm25)

    print("\n========== IPS VS NAIVE ==========")
    print("Improved:", improved_naive)
    print("Worsened:", worsened_naive)

    # Inspect each affected query only once.
    affected = list(dict.fromkeys(
        improved_bm25
        + worsened_bm25
        + improved_naive
        + worsened_naive
    ))

    print("\n========== DETAILED QUERY INSPECTION ==========")

    for query_id in affected:
        inspect_query(query_id, predictions)

    print("\nInspection completed.")


if __name__ == "__main__":
    main()
