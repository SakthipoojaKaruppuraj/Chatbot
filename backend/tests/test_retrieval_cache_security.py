import time
import unittest

from backend.cache.retrieval_cache import RetrievalCache


class TestRetrievalCacheSecurity(unittest.TestCase):

    def test_cache_miss(self):
        cache = RetrievalCache()
        self.assertIsNone(cache.get("missing-key"))

    def test_cache_hit(self):
        cache = RetrievalCache()
        cache.set("key", {"products": ["laptop"]})

        result = cache.get("key")

        self.assertEqual(result, {"products": ["laptop"]})

    def test_cache_expiration(self):
        cache = RetrievalCache(ttl_seconds=0.01)
        cache.set("key", {"products": ["laptop"]})

        time.sleep(0.02)

        self.assertIsNone(cache.get("key"))

    def test_lru_eviction(self):
        cache = RetrievalCache(max_size=2)

        cache.set("key1", "value1")
        cache.set("key2", "value2")

        # Refresh key1 so key2 becomes least recently used.
        cache.get("key1")

        cache.set("key3", "value3")

        self.assertEqual(cache.get("key1"), "value1")
        self.assertIsNone(cache.get("key2"))
        self.assertEqual(cache.get("key3"), "value3")

    def test_defensive_copy_on_set(self):
        cache = RetrievalCache()
        original = {"products": ["laptop"]}

        cache.set("key", original)
        original["products"].append("phone")

        self.assertEqual(
            cache.get("key"),
            {"products": ["laptop"]}
        )

    def test_defensive_copy_on_get(self):
        cache = RetrievalCache()
        cache.set("key", {"products": ["laptop"]})

        result = cache.get("key")
        result["products"].append("phone")

        self.assertEqual(
            cache.get("key"),
            {"products": ["laptop"]}
        )

    def test_cache_key_changes_when_index_version_changes(self):
        key1 = RetrievalCache.create_key(
            "gaming laptop",
            25,
            "version_1"
        )

        key2 = RetrievalCache.create_key(
            "gaming laptop",
            25,
            "version_2"
        )

        self.assertNotEqual(key1, key2)

    def test_cache_key_changes_when_top_k_changes(self):
        key1 = RetrievalCache.create_key(
            "gaming laptop",
            25,
            "version_1"
        )

        key2 = RetrievalCache.create_key(
            "gaming laptop",
            50,
            "version_1"
        )

        self.assertNotEqual(key1, key2)

    def test_cache_key_normalizes_whitespace_and_case(self):
        key1 = RetrievalCache.create_key(
            "Gaming Laptop",
            25,
            "version_1"
        )

        key2 = RetrievalCache.create_key(
            " gaming   laptop ",
            25,
            "version_1"
        )

        self.assertEqual(key1, key2)

    def test_clear_cache(self):
        cache = RetrievalCache()
        cache.set("key", "value")

        cache.clear()

        self.assertIsNone(cache.get("key"))


if __name__ == "__main__":
    unittest.main()