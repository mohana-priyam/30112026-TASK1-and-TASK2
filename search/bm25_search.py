import json
import re
from pathlib import Path

from rank_bm25 import BM25Okapi


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "chunks.json"


def tokenize(text):
    """Convert text into searchable tokens."""
    return re.findall(
        r"[a-zA-Z0-9]+(?:-[a-zA-Z0-9]+)*",
        text.lower()
    )


def load_chunks():
    with open(DATA_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


CHUNKS = load_chunks()

TOKENIZED_CHUNKS = [
    tokenize(chunk["text"]) for chunk in CHUNKS
]

BM25_INDEX = BM25Okapi(TOKENIZED_CHUNKS)


def bm25_search(query, k=20):
    """Retrieve the top-k chunks using BM25."""

    if not query.strip():
        return []

    scores = BM25_INDEX.get_scores(tokenize(query))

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


if __name__ == "__main__":
    results = bm25_search(
        "What is the employee attendance policy?",
        k=5
    )

    for result in results:
        print(result)

