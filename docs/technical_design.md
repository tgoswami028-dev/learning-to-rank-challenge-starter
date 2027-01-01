Technical Design: Learning to Rank from 100 Million Noisy User Interactions
1. Executive Summary
This document proposes a scalable learning-to-rank (LTR) system that uses noisy user interaction data to improve search-result relevance.
The system addresses three major challenges:
1. Noisy implicit feedback: clicks do not always indicate relevance.
2. Position bias: users are more likely to examine and click results shown at higher positions.
3. Sparse explicit feedback: reliable relevance judgments are available for only a small subset of interactions.
The proposed architecture uses a two-stage retrieval and ranking pipeline:
* BM25 retrieves a candidate set of documents.
* A machine-learning ranking model reorders candidates using query-document relevance features and debiased interaction signals.
LightGBM LambdaRank is proposed as the primary ranking algorithm because it supports efficient learning-to-rank on structured features.
Inverse propensity scoring (IPS) is incorporated into click-learning experiments to reduce the influence of position bias.
Two experiments were implemented on a smaller synthetic dataset. The results demonstrate the feasibility of the approach, while also revealing limitations caused by synthetic labels and sparse explicit judgments.

2. Problem Definition
2.1 Objective
Given a user query and a collection of documents, return an ordered list of documents that maximizes relevance to the query.
The system must learn from approximately 100 million historical user interactions, including:
* Search impressions
* Clicks
* Result positions
* Dwell time
* Explicit relevance feedback, where available
The central challenge is to estimate document relevance from incomplete and biased behavioural signals.
2.2 Key challenges
Challenge
Description
Proposed approach
Noisy clicks
Clicks may reflect position or presentation rather than relevance
Combine multiple signals and use propensity correction
Position bias
Higher-ranked results receive more examination
Inverse propensity weighting
Sparse judgments
Explicit relevance labels are limited
Semi-supervised and weak-supervision strategies
Scalability
Approximately 100M interactions
Distributed aggregation and partitioned processing
Ranking quality
Retrieved documents need accurate ordering
LightGBM LambdaRank
Feedback loops
Existing rankings influence future clicks
Randomized exploration and controlled experiments

3. Proposed System Architecture
3.1 High-level architecture
                 USER QUERY
                     |
                     v
             Query Processing
                     |
                     v
              BM25 Retrieval
                     |
                     v
             Candidate Documents
                     |
                     v
             Feature Generation
                     |
                     v
            Learning-to-Rank Model
              (LightGBM LambdaRank)
                     |
                     v
             Ranked Search Results
                     |
                     v
              User Interactions
                     |
                     v
             Event Data Pipeline
                     |
                     v
          Validation and Aggregation
                     |
                     v
          Bias Correction / Labels
                     |
                     v
             Model Training
                     |
                     v
            Offline Evaluation
                     |
                     v
              Model Registry
                     |
                     +------> Updated Ranker
3.2 Architecture components
A. Event ingestion
Collect interaction events from the search application.
Each event should contain, where available:
* event_id
* user_id or anonymized session_id
* query_id
* document_id
* timestamp
* displayed position
* impression indicator
* click indicator
* dwell duration
* explicit feedback
* experiment or ranking-policy identifier
A reliable event pipeline should support deduplication, schema validation, late-arriving events and event-time processing.
B. Data storage
Use distributed storage such as object storage with Parquet files.
Organize data by event date and, where appropriate, query or experiment identifier.
A data warehouse or distributed query engine can support aggregation and analytical workloads.
C. Data processing
Process raw interactions into query-document training examples.
Aggregate relevant behavioural signals while preserving the original event-level data for auditing and alternative label-generation strategies.
D. Retrieval
Use BM25 as the first-stage retrieval algorithm.
BM25 provides lexical matching and limits the ranking workload to a manageable candidate set.
E. Ranking
Use LightGBM LambdaRank to reorder retrieved documents.
The model learns relative document preferences within query groups rather than treating every document independently.
F. Evaluation and deployment
Evaluate new models offline before controlled online experiments.
Only promote a model when it satisfies relevance, latency and operational requirements.

4. Data Processing and Label Construction
4.1 Interaction signals
The training pipeline should distinguish between different levels of evidence.
Signal
Interpretation
Limitation
Impression
Document was displayed
Does not establish examination
Click
User selected the document
Influenced by position and presentation
Dwell time
Time spent after clicking
Can be noisy or misleading
Explicit feedback
User directly rated relevance
Usually sparse
Skipped result
Displayed but not clicked
Not necessarily irrelevant
A click should not automatically be treated as a positive relevance label, and an unclicked impression should not automatically be treated as irrelevant.
4.2 Relevance-label strategy
Use explicit relevance judgments as the highest-confidence supervision signal.
For implicit feedback, derive weaker labels using a combination of:
* Click behaviour
* Dwell-time thresholds
* Repeated interactions
* Position propensity
* Query-document features
A possible graded relevance scheme is:
Grade
Interpretation
3
Strong explicit relevance
2
Moderate relevance
1
Weak relevance
0
Explicitly judged irrelevant
The exact mapping of implicit signals to grades must be validated rather than assumed.
Where labels are uncertain, retain confidence weights or separate label sources instead of treating all generated labels as equally reliable.
4.3 Position-bias correction
A click is observed only when a user examines a result.
Let:
* (c_i) denote the observed click outcome.
* (e_i) denote the probability that result (i) is examined.
* (w_i) denote its inverse propensity weight.
The IPS weight is:
[
w_i = \frac{1}{\max(e_i,\epsilon)}
]
where (\epsilon) is a minimum propensity threshold.
To reduce variance, weights can be clipped:
[
w_i^{clip} = \min(w_i, w_{max})
]
The weighted learning objective can then give greater importance to observations that had a lower probability of being examined.
Important assumptions and limitations:
* Propensity estimates should represent the actual examination process.
* Propensities should be logged or estimated from suitable randomized experiments.
* Very small propensity values can produce high-variance weights.
* Clipping reduces variance but introduces bias.
* IPS does not automatically remove every form of selection bias or click noise.
For production, propensity estimation should be validated using randomized position interventions or other defensible counterfactual methods.

5. Candidate Retrieval and Ranking
5.1 Stage 1: BM25 retrieval
BM25 retrieves the top-K documents for each query.
The retrieval stage should prioritize:
* High recall
* Low latency
* Efficient indexing
* Reasonable candidate-set size
Candidate generation can combine lexical retrieval with additional sources such as semantic retrieval or business-specific filters when required.
5.2 Stage 2: Feature generation
For each query-document pair, generate features such as:
Lexical relevance
* BM25 score
* Query-document token overlap
* Title token overlap
* Body token overlap
* Exact query match
* Title exact match
Document properties
* Document length
* Title length
* Freshness
* Quality indicators
Behavioural features
* Historical click-through rate
* Dwell-time aggregates
* Query-document interaction frequency
* Position-corrected engagement statistics
Behavioural features must be calculated using training-period data only to avoid temporal leakage.
5.3 Stage 3: Learning-to-rank
Use LightGBM LambdaRank as the initial ranking model.
Training examples should be grouped by query_id.
The ranking objective optimizes relative ordering within each query group, with emphasis on ranking relevant documents higher.
Potential training features include lexical relevance, document properties and carefully aggregated behavioural statistics.
Position should not be used as a direct relevance feature simply because it is correlated with clicks. It is primarily a source of exposure bias and should be handled in the logging and debiasing pipeline.

6. Experimental Evaluation
6.1 Experimental dataset
The implemented experiments use a synthetic dataset with:
Dataset component
Size
Documents
5,000
Queries
1,000
Logged impressions
10,000
Unique documents in impressions
4,296
Overall click rate
35.04%
Explicit feedback coverage
8.07%
The generated dataset contains result positions, clicks, examination propensities, dwell times and sparse explicit relevance feedback.
6.2 Experiment 1: BM25 and LambdaRank
A candidate set of 100 documents per query was generated using:
* 40 BM25 candidates
* 30 hard negatives
* 30 random negatives
A graded synthetic relevance label was constructed using topic agreement and lexical overlap.
Query-level data splitting was used to separate training, validation and test queries.
Results
Metric
BM25
LambdaRank
NDCG@10
0.9998
0.9987
NDCG@20
0.9962
0.9987
NDCG@50
0.9992
0.9996
NDCG@100
0.9992
0.9996
Interpretation
The synthetic relevance definition is strongly aligned with lexical matching, which favours BM25 and produces a ceiling effect.
LambdaRank did not improve NDCG@10 in this experiment. Its small gains at deeper cutoffs should not be interpreted as strong evidence of general ranking superiority.
6.3 Experiment 2: Naive click learning versus IPS
A second experiment used the original 10,000 logged impressions.
Features were recomputed for the original query-document pairs rather than relying on the separate candidate set.
Two click-prediction models were trained:
1. Naive click model without propensity weighting.
2. IPS-weighted click model using inverse simulated examination probabilities, clipped at 10.
Result position was excluded from the model features. The inverse-propensity values were used as sample weights during click-model training.

Results

| Ranking method | NDCG@10 | Evaluated queries |
|---|---:|---:|
| BM25 | 0.991913 | 31 |
| Naive click model | 0.980960 | 31 |
| IPS-weighted click model | 0.978883 | 31 |

Query-level robustness

| Comparison | Improved | Worsened | Unchanged | Mean NDCG difference | Median difference |
|---|---:|---:|---:|---:|---:|
| IPS vs. BM25 | 2 | 3 | 26 | -0.013029 | 0.000000 |
| IPS vs. naive | 1 | 1 | 29 | -0.002077 | 0.000000 |

The IPS model improved over BM25 on q000428 and q000583, and worsened on q000333, q000377 and q000797. Compared with the naive model, IPS improved on q000998 and worsened on q000333. The median per-query difference was zero in both comparisons.

Evaluation details and interpretation

Only 31 test queries had at least two explicitly judged documents and were included in the explicit-label NDCG evaluation. For each query, NDCG was calculated using the explicitly judged documents; unjudged documents were excluded from the metric rather than assigned a relevance grade of zero. Thus, the metric evaluates the relative ordering of judged documents and does not fully assess the ordering of all ten displayed documents. The detailed ranking inspection includes unjudged documents for context, which can make displayed absolute ranks appear different from the judged-only NDCG calculation.

In this reproducible run, BM25 achieved the highest aggregate NDCG@10. Neither click model outperformed BM25, and IPS was slightly below the naive click model. Query-level changes were mixed and limited. These results do not demonstrate an overall benefit from IPS weighting. They should be interpreted cautiously because the evaluation is based on only 31 qualified queries, sparse explicit judgments and simulated examination probabilities.

These experiments demonstrate implementation feasibility, not production-scale effectiveness.
7. Scaling Strategy for 100 Million Interactions
The proposed architecture separates offline data processing from online ranking.
7.1 Offline processing
For 100 million interactions:
1. Ingest events into a durable event stream or batch landing zone.
2. Validate schemas and remove duplicates.
3. Store immutable raw events in partitioned Parquet format.
4. Aggregate query-document interaction statistics.
5. Estimate examination propensities.
6. Generate training labels and confidence weights.
7. Join training examples with document and query features.
8. Train the ranking model using distributed processing where necessary.
9. Evaluate and register the resulting model.
Suitable technologies include:
Component
Candidate technologies
Event ingestion
Kafka or managed event streaming
Storage
S3-compatible object storage, Parquet
Distributed processing
Apache Spark
Data querying
Trino or a cloud data warehouse
Feature processing
Spark SQL, Python
Ranking model
LightGBM LambdaRank
Experiment tracking
MLflow
Model serving
FastAPI or a dedicated inference service
Monitoring
Prometheus and Grafana
These are proposed technology choices, not components benchmarked in the current experiment.
7.2 Online serving
The online path should remain lightweight:
1. Receive and normalize a query.
2. Retrieve top-K candidates from the search index.
3. Generate ranking features.
4. Apply the latest approved ranking model.
5. Return the top-N documents.
6. Log impressions and ranking-policy information.
Feature computation and model inference should have explicit latency budgets.
7.3 Efficiency considerations
To keep the system scalable:
* Precompute document-level features.
* Cache frequently requested query results where appropriate.
* Batch feature computation.
* Avoid expensive joins in the online inference path.
* Use compact model representations.
* Monitor retrieval and ranking latency independently.
* Partition historical interaction data by time.
* Retrain incrementally or periodically based on data volume and drift.

8. Evaluation and Monitoring
8.1 Offline metrics
Use multiple metrics to evaluate retrieval and ranking:
* Recall@10 and Recall@100 for retrieval coverage.
* NDCG@10 for top-result relevance.
* NDCG@20 for deeper ranking quality.
* MRR for the position of the first relevant result.
Evaluate on query-level held-out data and use a separate temporal evaluation where possible.
8.2 Online evaluation
Use controlled A/B experiments to compare the existing ranking policy against the proposed model.
Monitor:
* Click-through rate
* Long-click rate
* Dwell-time distribution
* Search abandonment
* Query reformulation
* Explicit relevance feedback
* Business-specific conversion metrics, where applicable
Engagement metrics should not replace relevance metrics. A model that increases clicks may simply make results more attractive rather than more relevant.
8.3 Monitoring
Track:
* Feature distribution drift
* Query distribution drift
* Click-through-rate changes by position
* Propensity distribution
* Model latency
* Error rates
* Missing features
* Ranking-quality changes
Use alerts and rollback procedures when a deployed model violates agreed operational or quality thresholds.

9. Risks and Limitations
Risk
Impact
Mitigation
Noisy click labels
Incorrect relevance learning
Combine signals and retain confidence
Incorrect propensity estimates
Biased IPS correction
Randomized experiments and propensity validation
Sparse explicit feedback
Unreliable evaluation
Expand judged evaluation sets
Synthetic benchmark
Limited real-world generalization
Validate using production data
Temporal leakage
Inflated offline performance
Time-aware feature construction and splitting
Feedback loops
Reinforcement of existing ranking bias
Controlled exploration
Feature drift
Degraded ranking quality
Monitoring and retraining
High training cost
Delayed model updates
Partitioning and efficient aggregation
Experimental limitations
The current implementation has important limitations:
1. The experiments use synthetic data rather than real production interactions.
2. The first experiment's synthetic labels are strongly aligned with lexical matching.
3. Explicit relevance is available for only 8.07% of logged impressions.
4. Only 31 test queries qualified for the second experiment's explicit-label evaluation.
5. The IPS experiment uses simulated examination probabilities, which are more readily available than reliable real-world propensities.
6. The experiments do not benchmark 100-million-event processing or production serving latency.
These limitations should be considered when interpreting the experimental results.

10. Conclusion
This project develops and evaluates a two-stage learning-to-rank approach using BM25 retrieval, LightGBM LambdaRank and click-based learning with inverse propensity weighting.
The experiments show that behavioural signals can be incorporated into ranking models and that position-aware weighting can be evaluated as a method for addressing examination bias.
However, in the reproducible click-model run, neither the naive nor the IPS-weighted click model outperformed BM25 on aggregate NDCG@10. Query-level analysis showed mixed changes, while sparse explicit judgments limit the strength of any conclusion.
The proposed production architecture addresses these challenges through reliable event collection, distributed processing, propensity estimation, query-grouped ranking, controlled online evaluation and continuous monitoring. Further work should expand explicit judgments and validate propensity estimates before claiming that IPS improves ranking quality.
The next stage of development should prioritize larger relevance-judgment coverage, more realistic click simulations, stronger counterfactual evaluation and production-scale performance testing.

