from search.bm25_search import bm25_search
from search.vector_search import vector_search


def hybrid_search(query, k=20, weight=0.5):
    """
    Weighted Reciprocal Rank Fusion.

    weight = 1.0 -> BM25 only
    weight = 0.0 -> Vector only
    weight = 0.5 -> Equal contribution
    """

    if not 0 <= weight <= 1:
        raise ValueError("Weight must be between 0 and 1")

    bm25_results = bm25_search(query, k=25)
    vector_results = vector_search(query, k=25)

    scores = {}
    lookup = {}

    for result in bm25_results:
        key = result["text"]

        scores[key] = scores.get(key, 0) + (
            weight / (60 + result["rank"])
        )

        lookup[key] = result

    for result in vector_results:
        key = result["text"]

        scores[key] = scores.get(key, 0) + (
            (1 - weight) / (60 + result["rank"])
        )

        lookup[key] = result

    ranked_keys = sorted(
        scores,
        key=lambda key: scores[key],
        reverse=True
    )[:k]

    final_results = []

    for rank, key in enumerate(ranked_keys, start=1):
        result = lookup[key].copy()

        result["rank"] = rank
        result["rrf_score"] = scores[key]

        final_results.append(result)

    return final_results


if __name__ == "__main__":

    results = hybrid_search(
        "What is the employee attendance policy?",
        k=20,
        weight=0.5
    )

    print("\nHYBRID SEARCH RESULTS")
    print("=" * 50)

    for result in results:
        print(f"\nRank: {result['rank']}")
        print(f"Source: {result['metadata']['source']}")
        print(f"RRF Score: {result['rrf_score']:.6f}")
        print(f"Text: {result['text'][:200]}")

