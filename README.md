
# Cross-Encoder Reranker and Configurable Retrieval Pipeline

## 1. Project Overview

This project combines hybrid information retrieval, Cross-Encoder reranking, configurable retrieval settings, and caching.

It retrieves relevant document chunks using BM25 and TF-IDF vector search, then optionally reranks the retrieved results using a Cross-Encoder model.

## 2. Technologies Used

- Python 3.15
- Sentence Transformers
- PyTorch
- BM25 (rank-bm25)
- TF-IDF and cosine similarity (scikit-learn)
- YAML configuration
- JSON caching
- CSV evaluation reports

## 3. Project Structure

```text
cross_encoder_retrieval_project/
├── config/
│   └── config.yaml
├── data/
│   └── chunks.json
├── search/
│   ├── bm25_search.py
│   ├── vector_search.py
│   ├── hybrid_search.py
│   └── reranker.py
├── pipeline/
│   ├── retrieval_pipeline.py
│   └── config_evaluation.py
├── cache/
│   ├── reranker_cache.py
│   └── reranker_cache.json
├── reports/
│   └── pipeline_quality_comparison.csv
├── tests/
│   └── test_pipeline.py
├── main.py
├── requirements.txt
└── README.md
```

## 4. Retrieval Methods

### BM25 Search
Uses keyword-based ranking to retrieve relevant document chunks.

### Vector Search
Uses TF-IDF vectors and cosine similarity to identify relevant documents based on text similarity.

### Hybrid Search
Combines BM25 and vector search using Reciprocal Rank Fusion (RRF).

### Cross-Encoder Reranking
Uses `cross-encoder/ms-marco-MiniLM-L-6-v2` to score query-document pairs and reorder retrieved results.

## 5. Bi-Encoder vs Cross-Encoder

1. A bi-encoder independently converts queries and documents into vector representations, making retrieval fast.
2. A cross-encoder processes the query and document together to calculate a relevance score.
3. A common retrieval architecture uses a fast retriever to select candidates and a cross-encoder to rerank the most relevant candidates.

Note: This project's current vector-search baseline uses TF-IDF rather than a neural bi-encoder.

## 6. Configurable Settings

Settings are maintained in `config/config.yaml`.

- `use_bm25`: Enables or disables BM25 retrieval.
- `use_vector`: Enables or disables vector retrieval.
- `use_reranker`: Enables or disables Cross-Encoder reranking.
- `top_k`: Number of final results.
- `retrieval_depth`: Number of candidate chunks retrieved before reranking.
- `chunk_size`: Target chunk size for document ingestion.
- `batch_size`: Cross-Encoder prediction batch size.
- `cache_enabled`: Cache configuration setting.

The existing dataset is already chunked and stored in `data/chunks.json`.

## 7. Evaluation

The Cross-Encoder evaluation uses 10 questions.

For each question, the project records:
- Correct chunk position before reranking.
- Correct chunk position after reranking.
- Reranking latency.

### Observed Results

- All 10 expected chunks were found in the top 20 hybrid results.
- All 10 expected chunks remained in the final top 5.
- Two questions improved from rank 2 to rank 1.
- No expected chunk was lost from the top 5.

Average reranking latency: approximately 514.18 ms per question in the recorded run.

## 8. Cache Bonus

The project stores Cross-Encoder scores in a JSON cache.

Observed test:
- First execution: 433.36 ms (cache MISS).
- Second execution: 13.40 ms (cache HIT).
- Time reduction: 96.91%.

## 9. Manual Quality Evaluation

Five questions are compared with reranking enabled and disabled.

The generated CSV report is:

`reports/pipeline_quality_comparison.csv`

Review the retrieved context and manually mark each result:
- Correct
- Partly Correct
- Wrong

## 10. Run the Project

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Run Cross-Encoder evaluation:

```bash
python main.py
```

Run configurable retrieval:

```bash
python -m pipeline.retrieval_pipeline
```

Run configuration comparison:

```bash
python -m pipeline.config_evaluation
```

Test caching:

```bash
python -m search.reranker
```

Run unit tests:

```bash
python -m unittest discover -s tests -v
```

## 11. Cross-Encoder Model

Model: `cross-encoder/ms-marco-MiniLM-L-6-v2`

The model is downloaded automatically from Hugging Face when first loaded.