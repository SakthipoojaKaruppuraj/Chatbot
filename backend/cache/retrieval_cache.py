import hashlib
import json
import operator
import sys
import threading
import time
from array import array
from collections import OrderedDict
from copy import deepcopy

from backend.config import logger


class RetrievalCache:

    def __init__(self, max_size=100, ttl_seconds=1800):
        self.max_size = max_size
        self.ttl_seconds = ttl_seconds
        self._cache = OrderedDict()
        self._aliases = {}
        self._lock = threading.Lock()

    @staticmethod
    def _normalize_query(query) -> str:
        return " ".join(str(query).lower().split())

    @staticmethod
    def _normalize_category_scope(category_scope) -> str:
        if category_scope is None:
            return "ALL"

        if isinstance(category_scope, (list, tuple, set)):
            normalized = sorted(
                {
                    str(item).strip()
                    for item in category_scope
                    if str(item).strip()
                }
            )
            if not normalized:
                return "ALL"
            return json.dumps(normalized, ensure_ascii=False, separators=(",", ":"))

        text = str(category_scope).strip()
        return text if text else "ALL"

    @staticmethod
    def _hash_allowed_vector_ids(allowed_vector_ids) -> str:
        if allowed_vector_ids is None:
            return "ALL"

        if isinstance(allowed_vector_ids, (str, bytes, dict)) or not hasattr(
            allowed_vector_ids, "__iter__"
        ):
            raise TypeError("allowed_vector_ids must be a collection of integers.")

        normalized_ids = set()
        for vector_id in allowed_vector_ids:
            if isinstance(vector_id, bool) or type(vector_id).__name__ == "bool_":
                raise TypeError("allowed_vector_ids must contain only integers.")
            try:
                normalized_ids.add(operator.index(vector_id))
            except TypeError as exc:
                raise TypeError(
                    "allowed_vector_ids must contain only integers."
                ) from exc

        if not normalized_ids:
            return "EMPTY"

        unique_sorted = sorted(normalized_ids)
        try:
            id_array = array("q", unique_sorted)
            if sys.byteorder != "little":
                id_array.byteswap()
            raw_bytes = id_array.tobytes()
        except OverflowError:
            raw_bytes = ",".join(str(vid) for vid in unique_sorted).encode("utf-8")

        digest = hashlib.sha256(raw_bytes).hexdigest()
        return f"SET:{len(unique_sorted)}:{digest}"

    @classmethod
    def create_key(
        cls,
        semantic_query,
        top_k,
        index_version,
        allowed_vector_ids=None,
        category_scope=None,
    ):
        normalized_query = cls._normalize_query(semantic_query)
        normalized_scope = cls._normalize_category_scope(category_scope)
        vector_scope_hash = cls._hash_allowed_vector_ids(allowed_vector_ids)

        payload = json.dumps(
            [
                normalized_query,
                int(top_k),
                str(index_version),
                normalized_scope,
                vector_scope_hash,
            ],
            ensure_ascii=False,
            separators=(",", ":"),
        )

        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    @classmethod
    def create_repeat_query_key(
        cls,
        user_query,
        top_k,
        index_version,
        intent_type,
        filters=None,
        allowed_vector_ids=None,
        category_scope=None,
        uses_previous_products=False,
        ranking_preference="RECOMMENDED",
    ):
        """
        Build a scope-isolated key for standalone repeat queries whose
        Gemini semantic_description phrasing varies across calls.
        """
        if uses_previous_products:
            return None

        if not isinstance(user_query, str) or not user_query.strip():
            return None

        normalized_query = cls._normalize_query(user_query)
        normalized_scope = cls._normalize_category_scope(category_scope)
        vector_scope_hash = cls._hash_allowed_vector_ids(allowed_vector_ids)

        payload = json.dumps(
            [
                "repeat_v1",
                normalized_query,
                str(intent_type or ""),
                filters or {},
                str(ranking_preference or "RECOMMENDED"),
                int(top_k),
                str(index_version),
                normalized_scope,
                vector_scope_hash,
            ],
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
        )

        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _purge_aliases_for_target(self, target_key: str) -> None:
        stale_aliases = [
            alias
            for alias, mapped_key in self._aliases.items()
            if mapped_key == target_key
        ]
        for alias in stale_aliases:
            del self._aliases[alias]

    def get(self, key, alias_key=None):
        with self._lock:
            lookup_key = key
            entry = self._cache.get(lookup_key)
            used_alias = False

            if entry is None and alias_key is not None:
                mapped_key = self._aliases.get(alias_key)
                if mapped_key is not None:
                    entry = self._cache.get(mapped_key)
                    if entry is not None:
                        lookup_key = mapped_key
                        used_alias = True
                    else:
                        del self._aliases[alias_key]

            if entry is None:
                logger.info(
                    "Retrieval cache MISS | key=%s | entries=%d",
                    str(key)[:12],
                    len(self._cache),
                )
                return None

            cached_at, value = entry

            if time.monotonic() - cached_at >= self.ttl_seconds:
                del self._cache[lookup_key]
                self._purge_aliases_for_target(lookup_key)
                logger.info(
                    "Retrieval cache EXPIRED | key=%s | entries=%d",
                    str(lookup_key)[:12],
                    len(self._cache),
                )
                return None

            self._cache.move_to_end(lookup_key)
            if used_alias:
                logger.info(
                    "Retrieval cache HIT | key=%s | via_alias=%s | entries=%d",
                    str(lookup_key)[:12],
                    str(alias_key)[:12],
                    len(self._cache),
                )
            else:
                logger.info(
                    "Retrieval cache HIT | key=%s | entries=%d",
                    str(lookup_key)[:12],
                    len(self._cache),
                )

            return deepcopy(value)

    def set(self, key, value, alias_key=None):
        with self._lock:
            self._cache[key] = (
                time.monotonic(),
                deepcopy(value),
            )
            self._cache.move_to_end(key)

            if alias_key is not None:
                self._aliases[alias_key] = key

            evicted = 0
            while len(self._cache) > self.max_size:
                evicted_key, _ = self._cache.popitem(last=False)
                self._purge_aliases_for_target(evicted_key)
                evicted += 1

            logger.info(
                "Retrieval cache STORE | key=%s | entries=%d | evicted=%d",
                str(key)[:12],
                len(self._cache),
                evicted,
            )

    def clear(self):
        with self._lock:
            cleared_entries = len(self._cache)
            self._cache.clear()
            self._aliases.clear()

        logger.info(
            "Retrieval cache CLEAR | cleared_entries=%d | entries=0",
            cleared_entries,
        )
