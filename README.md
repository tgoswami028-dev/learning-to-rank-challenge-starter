# Learning to Rank from 100 Million Noisy User Interactions

A two-stage search ranking system using BM25 retrieval, LightGBM LambdaRank, and position-bias-aware click learning.

## Project Overview

This project explores how to improve search ranking using noisy user interaction data.

The proposed system addresses:

- Noisy implicit feedback from clicks and dwell time.
- Position bias in displayed search results.
- Sparse explicit relevance judgments.
- Efficient retrieval and ranking at large interaction volumes.

The project includes two reproducible experiments on a smaller synthetic dataset and a proposed architecture for scaling to approximately 100 million interactions.

## System Approach

The proposed ranking pipeline consists of:

1. **Candidate retrieval:** BM25 retrieves relevant candidate documents.
2. **Feature engineering:** Query-document lexical and document-level features are generated.
3. **Learning to rank:** LightGBM LambdaRank reorders candidate documents.
4. **Click learning:** Naive and IPS-weighted click models learn from logged impressions.
5. **Evaluation:** NDCG, Recall and query-level robustness analysis are used to compare ranking approaches.

## Repository Structure

```text
learning-to-rank-challenge/
│
├── data/
│   ├── documents.csv
│   ├── queries.csv
│   └── interactions.csv
│
├── src/
│   ├── generate_data.py
│   ├── bm25_baseline.py
│   ├── build_candidates.py
│   ├── build_features.py
│   ├── train_ranker.py
│   ├── diagnose_labels.py
│   ├── diagnose_ranking.py
│   ├── evaluate_ranking_depth.py
│   ├── diagnose_interactions.py
│   ├── train_click_models.py
│   ├── analyze_click_model_stability.py
│   └── inspect_improved_queries.py
│
├── docs/
│   └── technical_design.md
│
├── models/
│   ├── lambdarank_model.txt
│   ├── naive_click_model.txt
│   └── ips_click_model.txt
│
├── results/
│   ├── bm25_metrics.csv
│   ├── bm25_candidates.csv
│   ├── ranking_features.csv
│   ├── train_features.csv
│   ├── validation_features.csv
│   ├── test_features.csv
│   ├── test_predictions.csv
│   ├── feature_importance.csv
│   ├── ranking_depth_comparison.csv
│   ├── click_model_test_predictions.csv
│   ├── click_model_comparison.csv
│   └── click_model_query_level_comparison.csv
│
├── requirements.txt
└── README.md
```

## Dataset

The experiments use a synthetic dataset.

| Component | Records |
|---|---:|
| Documents | 5,000 |
| Queries | 1,000 |
| Logged impressions | 10,000 |
| Unique documents in impressions | 4,296 |
| Overall click rate | 35.04% |
| Explicit feedback coverage | 8.07% |

Interaction records include document position, click outcomes, examination propensity, dwell time and explicit relevance feedback.

## Experiments

### Experiment 1: BM25 vs. LambdaRank

A candidate set of 100 documents per query was constructed using BM25 candidates, hard negatives and random negatives.

The LightGBM LambdaRank model was trained using query-grouped relevance data.

| Metric | BM25 | LambdaRank |
|---|---:|---:|
| NDCG@10 | 0.9998 | 0.9987 |
| NDCG@20 | 0.9962 | 0.9987 |
| NDCG@50 | 0.9992 | 0.9996 |
| NDCG@100 | 0.9992 | 0.9996 |

The synthetic relevance labels favour lexical matching, creating a ceiling effect for BM25. Therefore, the experiment does not establish a meaningful LambdaRank improvement at the top 10 positions.

### Experiment 2: Click-based Ranking

Two click-prediction models were trained:

- Naive click model.
- IPS-weighted click model.

The IPS model uses simulated examination probabilities to calculate inverse propensity weights, clipped at 10.

| Model | NDCG@10 | Evaluated queries |
|---|---:|---:|
| BM25 | **0.991913** | 31 |
| Naive click model | 0.980960 | 31 |
| IPS-weighted click model | 0.978883 | 31 |

In this reproducible run, neither click model outperformed the BM25 baseline. The IPS-weighted model was also slightly below the naive click model.

**Query-level robustness**

| Comparison | Improved | Worsened | Unchanged | Mean NDCG difference | Median difference |
|---|---:|---:|---:|---:|---:|
| IPS vs. BM25 | 2 | 3 | 26 | -0.013029 | 0.000000 |
| IPS vs. naive | 1 | 1 | 29 | -0.002077 | 0.000000 |

Affected queries:

- IPS vs. BM25: improved on `q000428` and `q000583`; worsened on `q000333`, `q000377` and `q000797`.
- IPS vs. naive: improved on `q000998`; worsened on `q000333`.

The click-model evaluation includes only 31 test queries with at least two explicitly judged documents. NDCG is calculated using the judged documents for each query; unjudged documents are excluded from the metric rather than treated as irrelevant. Consequently, the metric assesses the relative ordering of judged documents, not the complete ten-document ranking. These results do not establish a benefit from IPS weighting and should be interpreted cautiously.

## Reproducibility

### Requirements

- Python 3.11
- Virtual environment
- Dependencies listed in `requirements.txt`

### Environment setup

Windows CMD:

```cmd
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### Generate synthetic data

```cmd
python src\generate_data.py
```

### Run Experiment 1

```cmd
python src\bm25_baseline.py
python src\build_candidates.py
python src\build_features.py
python src\train_ranker.py
python src\diagnose_ranking.py
python src\evaluate_ranking_depth.py
```

### Run Experiment 2

```cmd
python src\diagnose_interactions.py
python src\train_click_models.py
python src\analyze_click_model_stability.py
python src\inspect_improved_queries.py
```

Scripts save generated features, predictions, metrics and trained models in the `results/` and `models/` directories.

Note: Running the data-generation and training scripts may overwrite generated datasets and experiment outputs.

## Production Scaling Proposal

For approximately 100 million interactions, the proposed architecture uses:

- Kafka or managed event streaming for ingestion.
- Parquet and object storage for durable event data.
- Apache Spark for distributed aggregation.
- BM25 for first-stage retrieval.
- LightGBM LambdaRank for second-stage ranking.
- IPS or doubly robust approaches for counterfactual learning.
- MLflow for model tracking.
- Monitoring and controlled A/B experiments for deployment.

These are proposed production components; they were not benchmarked at 100-million-event scale in this project.

## Limitations

- Experiments use synthetic rather than real-world data.
- Synthetic relevance labels are strongly aligned with lexical matching.
- Explicit relevance judgments are sparse.
- The click-model evaluation covers only 31 qualified test queries with at least two explicit judgments each.
- Click-model NDCG is computed over judged documents only; unjudged documents are excluded, so it does not fully assess the complete displayed ranking.
- Examination probabilities are simulated.
- Production-scale throughput and latency have not been measured.

See [`docs/technical_design.md`](docs/technical_design.md) for the detailed architecture, methodology, results, assumptions and limitations.

## Conclusion

The project demonstrates a reproducible approach to learning-to-rank with noisy interactions, combining lexical retrieval, supervised ranking and position-aware click learning.

In these synthetic experiments, BM25 remained a very strong baseline, and neither click model improved aggregate NDCG@10. The results highlight the importance of query-level analysis, broader explicit relevance judgments and careful counterfactual evaluation before concluding that propensity weighting improves ranking quality.