import time
import hashlib
import threading
from collections import OrderedDict
from copy import deepcopy


class RetrievalCache:

    def __init__(self, max_size=100, ttl_seconds=1800):

        self.max_size = max_size
        self.ttl_seconds = ttl_seconds

        self._cache = OrderedDict()
        self._lock = threading.Lock()

    @staticmethod
    def create_key(semantic_query, top_k, index_version):

        normalized_query = " ".join(
            semantic_query.lower().split()
        )

        raw_key = (
            f"{normalized_query}|{top_k}|{index_version}"
        )

        return hashlib.sha256(
            raw_key.encode("utf-8")
        ).hexdigest()

    def get(self, key):

        with self._lock:

            entry = self._cache.get(key)

            if entry is None:
                print("[RETRIEVAL CACHE] MISS")
                return None

            cached_at, value = entry

            if time.monotonic() - cached_at >= self.ttl_seconds:

                del self._cache[key]

                print("[RETRIEVAL CACHE] EXPIRED")
                return None

            self._cache.move_to_end(key)

            print("[RETRIEVAL CACHE] HIT")

            return deepcopy(value)

    def set(self, key, value):

        with self._lock:

            self._cache[key] = (
                time.monotonic(),
                deepcopy(value)
            )

            self._cache.move_to_end(key)

            while len(self._cache) > self.max_size:
                self._cache.popitem(last=False)

            print(
                f"[RETRIEVAL CACHE] SAVED | "
                f"Entries: {len(self._cache)}"
            )

    def clear(self):

        with self._lock:
            self._cache.clear()

        print("[RETRIEVAL CACHE] CLEARED")
