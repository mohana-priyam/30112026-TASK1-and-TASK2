import time
from pathlib import Path
import yaml

BASE_DIR = Path(__file__).resolve().parent.parent
CONFIG_PATH = BASE_DIR / "config" / "config.yaml"


def load_config():
    """Load retrieval settings from YAML."""

    with open(CONFIG_PATH, "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    return config

from search.bm25_search import bm25_search
from search.vector_search import vector_search
from search.hybrid_search import hybrid_search
from search.reranker import rerank_results


class RetrievalPipeline:

    def __init__(self):
        self.config = load_config()

    def retrieve(self, query):

        settings = self.config["retrieval"]
        reranker_settings = self.config["reranker"]

        use_bm25 = settings["use_bm25"]
        use_vector = settings["use_vector"]
        use_reranker = settings["use_reranker"]

        top_k = settings["top_k"]
        retrieval_depth = settings["retrieval_depth"]

        if not use_bm25 and not use_vector:
            raise ValueError(
                "At least one retrieval method must be enabled."
            )

        start_time = time.perf_counter()

        if use_bm25 and use_vector:
            results = hybrid_search(
                query,
                k=retrieval_depth
            )

        elif use_bm25:
            results = bm25_search(
                query,
                k=retrieval_depth
            )

        else:
            results = vector_search(
                query,
                k=retrieval_depth
            )

        retrieval_time = (
            time.perf_counter() - start_time
        ) * 1000

        reranking_time = 0.0

        if use_reranker:
            results, reranking_time = rerank_results(
    query,
    results,
    top_k=top_k,
    batch_size=reranker_settings["batch_size"],
    cache_enabled=self.config["evaluation"]["cache_enabled"]
)
        else:
            results = results[:top_k]

        return {
            "query": query,
            "results": results,
            "retrieval_time_ms": retrieval_time,
            "reranking_time_ms": reranking_time,
            "total_time_ms": retrieval_time + reranking_time,
            "reranker_enabled": use_reranker
        }


if __name__ == "__main__":

    pipeline = RetrievalPipeline()

    query = "What is the employee attendance policy?"

    output = pipeline.retrieve(query)

    print("\nCONFIGURABLE RETRIEVAL PIPELINE")
    print("=" * 60)

    print("Query:", output["query"])
    print("Reranker enabled:", output["reranker_enabled"])

    for result in output["results"]:
        print("\nRank:", result["rank"])
        print("Source:", result["metadata"]["source"])
        print("Text:", result["text"][:200])

    print("\nRetrieval time: {:.2f} ms".format(
        output["retrieval_time_ms"]
    ))

    print("Reranking time: {:.2f} ms".format(
        output["reranking_time_ms"]
    ))

    print("Total time: {:.2f} ms".format(
        output["total_time_ms"]
    ))

