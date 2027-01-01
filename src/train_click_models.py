import os
import numpy as np
import pandas as pd

from rank_bm25 import BM25Okapi
from sklearn.model_selection import train_test_split
from sklearn.metrics import ndcg_score
from lightgbm import LGBMClassifier


os.makedirs("results", exist_ok=True)
os.makedirs("models", exist_ok=True)

RANDOM_STATE = 42
IPS_WEIGHT_CAP = 10.0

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


def tokenize(text):
    if pd.isna(text):
        return []
    return str(text).lower().split()


def overlap(query_tokens, document_tokens):
    if not query_tokens:
        return 0.0

    return len(set(query_tokens) & set(document_tokens)) / len(
        set(query_tokens)
    )


def build_features():
    print("Loading original datasets...")

    documents = pd.read_csv("data/documents.csv")
    queries = pd.read_csv("data/queries.csv")
    interactions = pd.read_csv("data/interactions.csv")

    documents = documents.fillna("")
    queries = queries.fillna("")

    documents["doc_id"] = documents["doc_id"].astype(str)
    queries["query_id"] = queries["query_id"].astype(str)
    interactions["doc_id"] = interactions["doc_id"].astype(str)
    interactions["query_id"] = interactions["query_id"].astype(str)

    documents = documents.reset_index(drop=True)

    print("Building BM25 index...")

    documents["combined_text"] = (
        documents["title"].astype(str)
        + " "
        + documents["body"].astype(str)
    )

    documents["tokens"] = documents["combined_text"].apply(tokenize)

    bm25 = BM25Okapi(documents["tokens"].tolist())

    doc_to_index = {
        doc_id: index
        for index, doc_id in enumerate(documents["doc_id"])
    }

    query_lookup = queries.set_index("query_id")["query"].to_dict()

    print("Building features for logged impressions...")

    rows = []
    score_cache = {}

    for interaction in interactions.itertuples(index=False):

        query_id = interaction.query_id
        doc_id = interaction.doc_id

        if query_id not in query_lookup or doc_id not in doc_to_index:
            continue

        query_text = str(query_lookup[query_id])
        query_tokens = tokenize(query_text)

        doc_index = doc_to_index[doc_id]
        doc = documents.iloc[doc_index]

        title = str(doc["title"])
        body = str(doc["body"])

        title_tokens = tokenize(title)
        body_tokens = tokenize(body)
        document_tokens = tokenize(
            title + " " + body
        )

        # Calculate BM25 scores once per unique query.
        if query_id not in score_cache:
            score_cache[query_id] = bm25.get_scores(query_tokens)

        bm25_score = float(
            score_cache[query_id][doc_index]
        )

        full_text = (title + " " + body).lower()
        query_lower = query_text.lower().strip()

        rows.append({
            "query_id": query_id,
            "doc_id": doc_id,

            "bm25_score": bm25_score,

            "query_doc_overlap": overlap(
                query_tokens, document_tokens
            ),

            "title_overlap": overlap(
                query_tokens, title_tokens
            ),

            "body_overlap": overlap(
                query_tokens, body_tokens
            ),

            "document_length": len(document_tokens),
            "title_length": len(title_tokens),
            "query_length": len(query_tokens),

            "exact_match": int(
                bool(query_lower) and query_lower in full_text
            ),

            "title_exact_match": int(
                bool(query_lower) and query_lower in title.lower()
            ),

            "clicked": int(interaction.clicked),
            "position": int(interaction.position),
            "exam_prob": float(interaction.simulated_exam_prob),
            "explicit_feedback": int(interaction.explicit_feedback),
            "explicit_relevance": interaction.explicit_relevance,
            "dwell_seconds": float(interaction.dwell_seconds),
        })

    return pd.DataFrame(rows)


def evaluate_explicit_ndcg(data, score_column):
    judged = data.dropna(
        subset=["explicit_relevance"]
    ).copy()

    query_scores = []

    for query_id, group in judged.groupby("query_id"):

        if len(group) < 2:
            continue

        relevance = group["explicit_relevance"].astype(int).to_numpy()
        predictions = group[score_column].to_numpy()

        score = ndcg_score(
            [relevance],
            [predictions],
            k=10
        )

        query_scores.append(score)

    if not query_scores:
        return np.nan, 0

    return float(np.mean(query_scores)), len(query_scores)


def main():
    data = build_features()

    # Split by query to prevent the same query appearing
    # in both training and test datasets.
    unique_queries = sorted(data["query_id"].unique())

    train_queries, temporary_queries = train_test_split(
        unique_queries,
        test_size=0.30,
        random_state=RANDOM_STATE
    )

    validation_queries, test_queries = train_test_split(
        temporary_queries,
        test_size=0.50,
        random_state=RANDOM_STATE
    )

    train = data[data["query_id"].isin(train_queries)].copy()
    validation = data[
        data["query_id"].isin(validation_queries)
    ].copy()

    test = data[data["query_id"].isin(test_queries)].copy()

    print("\n========== SPLIT SUMMARY ==========")
    print("Train impressions:", len(train))
    print("Validation impressions:", len(validation))
    print("Test impressions:", len(test))
    print(
        "Training click rate:",
        round(train["clicked"].mean(), 4)
    )

    X_train = train[FEATURES].fillna(0)
    y_train = train["clicked"]

    X_validation = validation[FEATURES].fillna(0)
    y_validation = validation["clicked"]

    X_test = test[FEATURES].fillna(0)

    model_parameters = {
        "n_estimators": 200,
        "learning_rate": 0.05,
        "num_leaves": 15,
        "max_depth": -1,
        "min_child_samples": 20,
        "random_state": RANDOM_STATE,
        "verbosity": -1,
        "n_jobs": -1,
    }

    print("\nTraining naive click model...")

    naive_model = LGBMClassifier(**model_parameters)

    naive_model.fit(
        X_train,
        y_train,
        eval_set=[(X_validation, y_validation)],
        callbacks=[]
    )

    print("Training IPS-weighted click model...")

    ips_model = LGBMClassifier(**model_parameters)

    weights = (
        1.0 / train["exam_prob"].clip(lower=0.01)
    ).clip(upper=IPS_WEIGHT_CAP)

    ips_model.fit(
        X_train,
        y_train,
        sample_weight=weights,
        eval_set=[(X_validation, y_validation)],
        callbacks=[]
    )

    test["naive_click_score"] = naive_model.predict_proba(
        X_test
    )[:, 1]

    test["ips_click_score"] = ips_model.predict_proba(
        X_test
    )[:, 1]

    test["bm25_ranking_score"] = test["bm25_score"]

    print("\n========== EXPLICIT-LABEL EVALUATION ==========")

    comparison = []

    for model_name, score_column in [
        ("BM25", "bm25_ranking_score"),
        ("Naive click model", "naive_click_score"),
        ("IPS click model", "ips_click_score"),
    ]:
        score, query_count = evaluate_explicit_ndcg(
            test,
            score_column
        )

        print(
            f"{model_name}: NDCG@10={score:.4f}, "
            f"evaluated queries={query_count}"
        )

        comparison.append({
            "model": model_name,
            "judged_query_count": query_count,
            "NDCG@10": score,
        })

    test.to_csv(
        "results/click_model_test_predictions.csv",
        index=False
    )

    pd.DataFrame(comparison).to_csv(
        "results/click_model_comparison.csv",
        index=False
    )

    naive_model.booster_.save_model(
        "models/naive_click_model.txt"
    )

    ips_model.booster_.save_model(
        "models/ips_click_model.txt"
    )

    print("\nSaved:")
    print("- results/click_model_test_predictions.csv")
    print("- results/click_model_comparison.csv")
    print("- models/naive_click_model.txt")
    print("- models/ips_click_model.txt")


if __name__ == "__main__":
    main()