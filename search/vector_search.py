from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from search.bm25_search import CHUNKS


class VectorSearch:

    def __init__(self):
        self.documents = [
            chunk["text"] for chunk in CHUNKS
        ]

        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            ngram_range=(1, 2)
        )

        self.document_vectors = (
            self.vectorizer.fit_transform(self.documents)
        )

    def search(self, query, k=20):

        if not query.strip():
            return []

        query_vector = self.vectorizer.transform([query])

        scores = cosine_similarity(
            query_vector,
            self.document_vectors
        )[0]

        ranked_indices = sorted(
            range(len(scores)),
            key=lambda index: scores[index],
            reverse=True
        )[:min(k, len(CHUNKS))]

        results = []

        for rank, index in enumerate(ranked_indices, start=1):
            results.append({
                "rank": rank,
                "text": CHUNKS[index]["text"],
                "metadata": CHUNKS[index]["metadata"],
                "score": float(scores[index])
            })

        return results


VECTOR_SEARCH = VectorSearch()


def vector_search(query, k=20):
    return VECTOR_SEARCH.search(query, k)


if __name__ == "__main__":

    results = vector_search(
        "What is the employee attendance policy?",
        k=5
    )

    print("\nVECTOR SEARCH RESULTS")
    print("=" * 50)

    for result in results:
        print(f"\nRank: {result['rank']}")
        print(f"Source: {result['metadata']['source']}")
        print(f"Score: {result['score']:.4f}")
        print(f"Text: {result['text'][:200]}")

