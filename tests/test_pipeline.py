import unittest
from pathlib import Path
import yaml

from search.bm25_search import bm25_search
from search.vector_search import vector_search
from search.hybrid_search import hybrid_search


BASE_DIR = Path(__file__).resolve().parent.parent
CONFIG_PATH = BASE_DIR / "config" / "config.yaml"


class TestRetrievalPipeline(unittest.TestCase):

    def test_config_file_exists(self):
        self.assertTrue(CONFIG_PATH.exists())

    def test_config_settings(self):
        with open(CONFIG_PATH, "r", encoding="utf-8") as file:
            config = yaml.safe_load(file)

        self.assertTrue(config["retrieval"]["use_bm25"])
        self.assertTrue(config["retrieval"]["use_vector"])
        self.assertEqual(config["retrieval"]["top_k"], 5)
        self.assertEqual(config["retrieval"]["chunk_size"], 500)
        self.assertTrue(config["evaluation"]["cache_enabled"])

    def test_bm25_empty_query(self):
        self.assertEqual(bm25_search(""), [])

    def test_vector_empty_query(self):
        self.assertEqual(vector_search(""), [])

    def test_hybrid_search_invalid_weight(self):
        with self.assertRaises(ValueError):
            hybrid_search("attendance policy", weight=1.5)

    def test_hybrid_search_returns_results(self):
        results = hybrid_search("employee attendance policy", k=5)
        self.assertIsInstance(results, list)
        self.assertGreater(len(results), 0)


if __name__ == "__main__":
    unittest.main()

