
from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import ndcg_score


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
MODELS_DIR = ROOT / "models"

FEATURES = [
    "bm25_score",
    "query_doc_overlap",
    "title_overlap",
    "body_overlap",
    "document_length",
    "title_length",
    "query_length",
    "exact_match",
    "title_exact_match",
]


def load_split(name):
    data = pd.read_csv(RESULTS_DIR / f"{name}_features.csv")
    data = data.sort_values("query_id").reset_index(drop=True)
    return data


def get_groups(data):
    return data.groupby("query_id", sort=True).size().tolist()


def mean_ndcg_at_10(data, scores):
    """Calculate mean per-query NDCG@10."""
    scored = data[["query_id", "relevance"]].copy()
    scored["score"] = scores

    query_scores = []

    for _, group in scored.groupby("query_id", sort=True):
        if group["relevance"].max() == 0:
            continue

        value = ndcg_score(
            [group["relevance"].to_numpy()],
            [group["score"].to_numpy()],
            k=10
        )
        query_scores.append(value)

    return float(np.mean(query_scores))


def evaluate(data, predictions):
    baseline = data["bm25_score"].to_numpy()
    return {
        "BM25 NDCG@10": mean_ndcg_at_10(data, baseline),
        "LightGBM NDCG@10": mean_ndcg_at_10(data, predictions),
    }


def main():
    print("Loading train, validation and test data...")

    train = load_split("train")
    validation = load_split("validation")
    test = load_split("test")

    X_train = train[FEATURES]
    y_train = train["relevance"]

    X_valid = validation[FEATURES]
    y_valid = validation["relevance"]

    X_test = test[FEATURES]

    train_groups = get_groups(train)
    valid_groups = get_groups(validation)

    print(f"Training queries: {len(train_groups)}")
    print(f"Validation queries: {len(valid_groups)}")
    print(f"Test queries: {test['query_id'].nunique()}")

    print("\nTraining LightGBM LambdaRank...")

    model = lgb.LGBMRanker(
        objective="lambdarank",
        metric="ndcg",
        n_estimators=500,
        learning_rate=0.05,
        num_leaves=31,
        max_depth=-1,
        min_child_samples=30,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        random_state=42,
        n_jobs=-1,
        importance_type="gain",
        label_gain=[0, 1, 3, 7],
        eval_at=[10]
    )

    model.fit(
        X_train,
        y_train,
        group=train_groups,
        eval_set=[(X_valid, y_valid)],
        eval_group=[valid_groups],
        callbacks=[
            lgb.early_stopping(stopping_rounds=50),
            lgb.log_evaluation(period=25)
        ]
    )

    print("\nBest iteration:", model.best_iteration_)

    # Validation comparison.
    valid_predictions = model.predict(
        X_valid,
        num_iteration=model.best_iteration_
    )

    validation_results = evaluate(validation, valid_predictions)

    # Final test evaluation, using the selected model.
    test_predictions = model.predict(
        X_test,
        num_iteration=model.best_iteration_
    )

    test_results = evaluate(test, test_predictions)

    print("\n========== VALIDATION RESULTS ==========")
    for name, value in validation_results.items():
        print(f"{name}: {value:.4f}")

    print("\n========== HELD-OUT TEST RESULTS ==========")
    for name, value in test_results.items():
        print(f"{name}: {value:.4f}")

    # Save trained model.
    MODELS_DIR.mkdir(exist_ok=True)
    model_path = MODELS_DIR / "lambdarank_model.txt"
    model.booster_.save_model(
        str(model_path),
        num_iteration=model.best_iteration_
    )

    # Save test predictions for reproducibility.
    output = test[["query_id", "doc_id", "relevance", "bm25_score"]].copy()
    output["lambdarank_score"] = test_predictions

    output.to_csv(
        RESULTS_DIR / "test_predictions.csv",
        index=False
    )

    # Save feature importance.
    importance = pd.DataFrame({
        "feature": FEATURES,
        "importance_gain": model.feature_importances_
    }).sort_values("importance_gain", ascending=False)

    importance.to_csv(
        RESULTS_DIR / "feature_importance.csv",
        index=False
    )

    print("\nFeature importance:")
    print(importance.to_string(index=False))

    print("\nSaved:")
    print("- models/lambdarank_model.txt")
    print("- results/test_predictions.csv")
    print("- results/feature_importance.csv")


if __name__ == "__main__":
    main()
