
import json
import hashlib
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent
CACHE_PATH = BASE_DIR / "cache" / "reranker_cache.json"


def generate_cache_key(query, results, model_name):

    content = {
        "query": query,
        "model": model_name,
        "documents": [
            result["text"] for result in results
        ]
    }

    serialized = json.dumps(
        content,
        sort_keys=True
    )

    return hashlib.sha256(
        serialized.encode("utf-8")
    ).hexdigest()


def load_cache():

    if not CACHE_PATH.exists():
        return {}

    try:
        with open(CACHE_PATH, "r", encoding="utf-8") as file:
            return json.load(file)

    except (json.JSONDecodeError, OSError):
        return {}


def save_cache(cache):

    CACHE_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(CACHE_PATH, "w", encoding="utf-8") as file:
        json.dump(
            cache,
            file,
            indent=4
        )


def get_cached_scores(key):

    cache = load_cache()
    return cache.get(key)


def store_cached_scores(key, scores):

    cache = load_cache()
    cache[key] = scores

    save_cache(cache)

