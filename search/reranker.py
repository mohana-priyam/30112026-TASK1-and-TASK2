import time
from sentence_transformers import CrossEncoder

from cache.reranker_cache import (
    generate_cache_key,
    get_cached_scores,
    store_cached_scores
)

MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

print("Loading Cross-Encoder model...")
RERANKER = CrossEncoder(MODEL_NAME, device="cpu")
print("Cross-Encoder model loaded successfully!")


def rerank_results(query, results, top_k=5, batch_size=16, cache_enabled=True):
    if not results:
        return [], 0.0

    start_time = time.perf_counter()

    scores = None
    cache_key = None

    if cache_enabled:
        cache_key = generate_cache_key(query, results, MODEL_NAME)
        cached_scores = get_cached_scores(cache_key)

        if cached_scores is not None:
            print("Reranker Cache: HIT")
            scores = cached_scores
        else:
            print("Reranker Cache: MISS")

    if scores is None:
        pairs = [(query, result["text"]) for result in results]

        scores = RERANKER.predict(
            pairs,
            batch_size=batch_size,
            show_progress_bar=False
        ).tolist()

        if cache_enabled:
            store_cached_scores(cache_key, scores)

    reranked_results = []

    for result, score in zip(results, scores):
        updated_result = result.copy()
        updated_result["cross_encoder_score"] = float(score)
        reranked_results.append(updated_result)

    reranked_results.sort(
        key=lambda item: item["cross_encoder_score"],
        reverse=True
    )

    for rank, result in enumerate(reranked_results, start=1):
        result["rank"] = rank

    elapsed_ms = (time.perf_counter() - start_time) * 1000

    return reranked_results[:top_k], elapsed_ms

if __name__ == "__main__":

    query = "What is the employee attendance policy?"

    from search.hybrid_search import hybrid_search

    retrieved_results = hybrid_search(query, k=20)

    print("\nFIRST RUN")
    first_results, first_time = rerank_results(
        query,
        retrieved_results,
        top_k=5
    )

    print("\nSECOND RUN")
    second_results, second_time = rerank_results(
        query,
        retrieved_results,
        top_k=5
    )

    print("\nCACHE PERFORMANCE")
    print("=" * 50)

    print("First run: {:.2f} ms".format(first_time))
    print("Second run: {:.2f} ms".format(second_time))

    if first_time > 0:
        improvement = (
            (first_time - second_time) / first_time
        ) * 100

        print("Time reduction: {:.2f}%".format(improvement))

