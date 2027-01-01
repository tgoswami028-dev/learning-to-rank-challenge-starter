
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import ndcg_score

ROOT = Path(__file__).resolve().parents[1]
data = pd.read_csv(ROOT / "results" / "test_predictions.csv")

K_VALUES = [10, 20, 50, 100]


def calculate_ndcg(df, score_column, k):
    scores = []

    for _, group in df.groupby("query_id", sort=True):
        relevance = group["relevance"].to_numpy()
        predictions = group[score_column].to_numpy()

        if relevance.max() == 0:
            continue

        score = ndcg_score(
            [relevance],
            [predictions],
            k=k
        )
        scores.append(score)

    return float(np.mean(scores))


print("\n========== RANKING DEPTH EVALUATION ==========")

results = []

for k in K_VALUES:
    bm25_score = calculate_ndcg(data, "bm25_score", k)
    ranker_score = calculate_ndcg(data, "lambdarank_score", k)

    results.append({
        "K": k,
        "BM25_NDCG": bm25_score,
        "LambdaRank_NDCG": ranker_score,
        "Difference": ranker_score - bm25_score
    })

result_df = pd.DataFrame(results)

print(result_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

output_path = ROOT / "results" / "ranking_depth_comparison.csv"
result_df.to_csv(output_path, index=False)

print(f"\nSaved: {output_path}")
