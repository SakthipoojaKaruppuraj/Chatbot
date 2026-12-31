import logging
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
from fastapi.testclient import TestClient
from sqlalchemy.exc import OperationalError

from backend.api.main import app
from backend.auth import dependencies as auth_deps
from backend.auth.service import AuthService
from backend.cache.retrieval_cache import RetrievalCache
from backend.config import logger as sago_logger
from backend.llm.llm_client import generate_response
from backend.main import ProductChatbot
from backend.memory import ConversationMemory
from backend.retrieval_systems.query_rewriter import ConversationalQueryRewriter
from backend.retrieval_systems.semantic_search import SemanticSearcher
from history.services.history_service import HistoryService


def _build_lightweight_chatbot(tmp_dir: Path) -> tuple[ProductChatbot, tuple[Path, Path, Path]]:
    idx_file = tmp_dir / "idx.faiss"
    meta_file = tmp_dir / "meta.jsonl"
    off_file = tmp_dir / "offsets.npy"
    idx_file.write_bytes(b"index-v1")
    meta_file.write_bytes(b"meta-v1")
    off_file.write_bytes(b"offsets-v1")

    chatbot = ProductChatbot.__new__(ProductChatbot)
    chatbot.retrieval_cache = RetrievalCache(max_size=10, ttl_seconds=60)
    chatbot.memory = ConversationMemory(max_turns=5)

    chatbot.query_processor = MagicMock()
    chatbot.query_processor.process_query.side_effect = (
        lambda text: np.ones(768, dtype=np.float32) / np.sqrt(768)
    )

    chatbot.semantic_searcher = MagicMock()
    chatbot.semantic_searcher.index = SimpleNamespace(ntotal=500)
    chatbot.semantic_searcher.search.return_value = [
        {"vector_id": 1, "similarity_score": 0.91},
    ]

    chatbot.metadata_retriever = MagicMock()
    chatbot.metadata_retriever.retrieve_metadata.return_value = [
        {
            "metadata": {
                "product_id": "B001",
                "parent_asin": "B001",
                "title": "Waterproof Outdoor Speaker",
                "main_category": "Electronics",
                "average_rating": 4.7,
                "rating_number": 250,
                "price": "$49.99",
                "store": "SoundCo",
                "categories": "Electronics > Speakers",
            }
        }
    ]
    chatbot.metadata_retriever.get_vector_ids_for_categories.return_value = list(range(30))

    chatbot.context_builder = MagicMock()
    chatbot.context_builder.build_context.return_value = "1. Waterproof Outdoor Speaker"

    chatbot.category_searcher = MagicMock()
    chatbot.category_searcher.search.return_value = [
        {"category_path": "Electronics > Speakers", "product_count": 30}
    ]
    chatbot.category_selector = MagicMock()
    chatbot.category_selector.select_categories.return_value = ["Electronics > Speakers"]

    chatbot.structured_retriever = MagicMock()
    chatbot.structured_retriever.filter_products.side_effect = lambda **kwargs: {
        "products": [
            {
                "parent_asin": "B001",
                "title": "Waterproof Outdoor Speaker",
                "main_category": "Electronics",
                "average_rating": 4.7,
                "rating_number": 250,
                "price": "$49.99",
                "store": "SoundCo",
                "categories": "Electronics > Speakers",
            }
        ],
        "total_matches": 1,
    }

    chatbot.query_rewriter = MagicMock()
    chatbot.answerability_validator = MagicMock()
    chatbot.answerability_validator.validate_product_relevance.return_value = {
        "status": "SUCCESS",
        "relevant_product_indices": [0],
    }
    chatbot.answerability_validator.validate_answerability.return_value = {
        "status": "ANSWERABLE",
        "reason": "Matched",
        "requested_attributes": [],
        "matching_product_indices": [0],
    }

    return chatbot, (idx_file, meta_file, off_file)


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
        cache.set("key", {"products": ["laptop"]}, alias_key="alias-1")

        time.sleep(0.02)

        self.assertIsNone(cache.get("key"))
        self.assertIsNone(cache.get("missing", alias_key="alias-1"))

    def test_lru_eviction(self):
        cache = RetrievalCache(max_size=2)

        cache.set("key1", "value1", alias_key="alias1")
        cache.set("key2", "value2", alias_key="alias2")

        # Refresh key1 so key2 becomes least recently used.
        cache.get("key1")

        cache.set("key3", "value3")

        self.assertEqual(cache.get("key1"), "value1")
        self.assertIsNone(cache.get("key2"))
        self.assertIsNone(cache.get("missing", alias_key="alias2"))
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
        cache.set("key", "value", alias_key="alias-key")

        cache.clear()

        self.assertIsNone(cache.get("key"))
        self.assertIsNone(cache.get("other", alias_key="alias-key"))

    def test_allowed_vector_ids_isolation_and_order_invariance(self):
        key_all = RetrievalCache.create_key(
            "waterproof speaker", 25, "v1", allowed_vector_ids=None
        )
        key_empty = RetrievalCache.create_key(
            "waterproof speaker", 25, "v1", allowed_vector_ids=[]
        )
        key_a1 = RetrievalCache.create_key(
            "waterproof speaker", 25, "v1", allowed_vector_ids=[30, 10, 20, 10]
        )
        key_a2 = RetrievalCache.create_key(
            "waterproof speaker", 25, "v1", allowed_vector_ids=(20, 30, 10)
        )
        key_b = RetrievalCache.create_key(
            "waterproof speaker", 25, "v1", allowed_vector_ids=[10, 20, 99]
        )

        self.assertEqual(key_a1, key_a2)
        self.assertEqual(len({key_all, key_empty, key_a1, key_b}), 4)

    def test_category_scope_isolation_and_collection_order_invariance(self):
        key_global = RetrievalCache.create_key(
            "laptop", 25, "v1", category_scope=None
        )
        key_cat_a = RetrievalCache.create_key(
            "laptop", 25, "v1", category_scope="Laptops"
        )
        key_cat_b = RetrievalCache.create_key(
            "laptop", 25, "v1", category_scope="Tablets"
        )
        key_list_1 = RetrievalCache.create_key(
            "laptop", 25, "v1", category_scope=["CatB", "CatA"]
        )
        key_list_2 = RetrievalCache.create_key(
            "laptop", 25, "v1", category_scope=["CatA", "CatB"]
        )

        self.assertEqual(key_list_1, key_list_2)
        self.assertEqual(len({key_global, key_cat_a, key_cat_b, key_list_1}), 4)

    def test_different_semantic_descriptions_miss_direct_retrieve(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            chatbot, (idx_file, meta_file, off_file) = _build_lightweight_chatbot(tmp_path)

            with (
                patch("backend.main.INDEX_PATH", idx_file),
                patch("backend.main.DATA_DIR", tmp_path),
            ):
                # Map filenames expected by DATA_DIR inside retrieve()
                (tmp_path / "embedding_metadata.jsonl").write_bytes(meta_file.read_bytes())
                (tmp_path / "metadata_offsets.npy").write_bytes(off_file.read_bytes())

                r1 = chatbot.retrieve(
                    user_query="portable waterproof speaker",
                    top_k=5,
                    semantic_description="portable waterproof music hearing device, wireless audio speaker",
                    allowed_vector_ids=[1, 2, 3],
                    category_scope="Electronics > Speakers",
                )
                r2 = chatbot.retrieve(
                    user_query="portable waterproof speaker",
                    top_k=5,
                    semantic_description="portable waterproof music hearing device, wireless audio speaker",
                    allowed_vector_ids=(3, 1, 2),
                    category_scope="Electronics > Speakers",
                )
                r_diff_desc = chatbot.retrieve(
                    user_query="portable waterproof speaker",
                    top_k=5,
                    semantic_description="outdoor wireless Bluetooth speaker with water resistance",
                    allowed_vector_ids=[1, 2, 3],
                    category_scope="Electronics > Speakers",
                )
                r_diff_ids = chatbot.retrieve(
                    user_query="portable waterproof speaker",
                    top_k=5,
                    semantic_description="portable waterproof music hearing device, wireless audio speaker",
                    allowed_vector_ids=[4, 5, 6],
                    category_scope="Electronics > Speakers",
                )
                r_diff_k = chatbot.retrieve(
                    user_query="portable waterproof speaker",
                    top_k=10,
                    semantic_description="portable waterproof music hearing device, wireless audio speaker",
                    allowed_vector_ids=[1, 2, 3],
                    category_scope="Electronics > Speakers",
                )

                # Mutate returned products from HIT and ensure cache copy stays intact.
                r2["products"].append({"metadata": {"product_id": "MUTATED"}})
                r2_again = chatbot.retrieve(
                    user_query="portable waterproof speaker",
                    top_k=5,
                    semantic_description="portable waterproof music hearing device, wireless audio speaker",
                    allowed_vector_ids=[1, 2, 3],
                    category_scope="Electronics > Speakers",
                )

                self.assertEqual(r1["cache"]["status"], "MISS")
                self.assertEqual(r2["cache"]["status"], "HIT")
                self.assertEqual(r_diff_desc["cache"]["status"], "MISS")
                self.assertEqual(r_diff_ids["cache"]["status"], "MISS")
                self.assertEqual(r_diff_k["cache"]["status"], "MISS")
                self.assertEqual(len(r2_again["products"]), 1)
                self.assertEqual(chatbot.query_processor.process_query.call_count, 4)

    def test_retrieve_invalidates_cache_when_index_file_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            chatbot, (idx_file, meta_file, off_file) = _build_lightweight_chatbot(tmp_path)
            (tmp_path / "embedding_metadata.jsonl").write_bytes(meta_file.read_bytes())
            (tmp_path / "metadata_offsets.npy").write_bytes(off_file.read_bytes())

            with (
                patch("backend.main.INDEX_PATH", idx_file),
                patch("backend.main.DATA_DIR", tmp_path),
            ):
                r1 = chatbot.retrieve(user_query="laptop", top_k=5)
                idx_file.write_bytes(b"index-v2-rebuilt")
                r2 = chatbot.retrieve(user_query="laptop", top_k=5)

            self.assertEqual(r1["cache"]["status"], "MISS")
            self.assertEqual(r2["cache"]["status"], "MISS")

    def test_repeat_query_cache_hit_across_semantic_description_variance_and_isolation(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            chatbot, (_, meta_file, off_file) = _build_lightweight_chatbot(tmp_path)
            idx_file = tmp_path / "idx.faiss"
            (tmp_path / "embedding_metadata.jsonl").write_bytes(meta_file.read_bytes())
            (tmp_path / "metadata_offsets.npy").write_bytes(off_file.read_bytes())

            empty_filters = {
                "min_price": None,
                "max_price": None,
                "min_price_inclusive": True,
                "max_price_inclusive": True,
                "min_rating": None,
                "max_rating": None,
                "min_rating_inclusive": True,
                "max_rating_inclusive": True,
            }
            price_filters = dict(empty_filters, max_price=100.0)

            analyses = [
                {
                    "intent": "NEW_SEARCH",
                    "intent_type": "PRODUCT_SEARCH",
                    "scope_status": "IN_SCOPE",
                    "search_query": "portable waterproof bluetooth speaker",
                    "semantic_description": (
                        "portable waterproof music hearing device, wireless audio speaker, "
                        "waterproof design suitable for outdoor use and travel"
                    ),
                    "filters": empty_filters,
                    "preferences": [],
                    "ranking_preference": "RECOMMENDED",
                    "uses_previous_products": False,
                    "clarification_needed": False,
                    "clarification_message": None,
                },
                {
                    "intent": "NEW_SEARCH",
                    "intent_type": "PRODUCT_SEARCH",
                    "scope_status": "IN_SCOPE",
                    "search_query": "portable waterproof bluetooth speaker",
                    "semantic_description": (
                        "Portable waterproof music hearing device, specifically wireless "
                        "Bluetooth speakers designed for outdoor or wet environments."
                    ),
                    "filters": empty_filters,
                    "preferences": [],
                    "ranking_preference": "RECOMMENDED",
                    "uses_previous_products": False,
                    "clarification_needed": False,
                    "clarification_message": None,
                },
                # Different filter constraint must MISS rather than reusing cached entry.
                {
                    "intent": "NEW_SEARCH",
                    "intent_type": "FILTER_SEARCH",
                    "scope_status": "IN_SCOPE",
                    "search_query": "portable waterproof bluetooth speaker under $100",
                    "semantic_description": (
                        "Portable waterproof music hearing device, specifically wireless "
                        "Bluetooth speakers designed for outdoor or wet environments."
                    ),
                    "filters": price_filters,
                    "preferences": [],
                    "ranking_preference": "RECOMMENDED",
                    "uses_previous_products": False,
                    "clarification_needed": False,
                    "clarification_message": None,
                },
            ]
            chatbot.query_rewriter.analyze_query.side_effect = analyses

            with (
                patch("backend.main.INDEX_PATH", idx_file),
                patch("backend.main.DATA_DIR", tmp_path),
                patch("backend.main.generate_chatbot_response", return_value="Here are speakers."),
            ):
                res1 = chatbot.chat("portable waterproof speaker")
                res2 = chatbot.chat("portable waterproof speaker")
                res3 = chatbot.chat("portable waterproof speaker")

            self.assertEqual(res1["cache"]["status"], "MISS")
            self.assertEqual(res2["cache"]["status"], "HIT")
            self.assertEqual(res3["cache"]["status"], "MISS")
            # Second request skipped embedding & FAISS via repeat alias; third ran fresh.
            self.assertEqual(chatbot.semantic_searcher.search.call_count, 2)

            # Follow-up queries (uses_previous_products=True) never generate a repeat alias.
            self.assertIsNone(
                RetrievalCache.create_repeat_query_key(
                    user_query="show cheaper ones",
                    top_k=40,
                    index_version="v1",
                    intent_type="FOLLOW_UP",
                    uses_previous_products=True,
                )
            )

    def test_query_rewriter_caches_standalone_catalog_request_safely(self):
        rewriter = ConversationalQueryRewriter()
        payload = (
            '{"intent_type":"CATALOG_REQUEST","scope_status":"IN_SCOPE",'
            '"search_query":"wireless headphones","semantic_description":"wireless headphones catalog",'
            '"filters":{"min_price":null,"max_price":null,"min_price_inclusive":true,'
            '"max_price_inclusive":true,"min_rating":null,"max_rating":null,'
            '"min_rating_inclusive":true,"max_rating_inclusive":true},'
            '"preferences":[],"ranking_preference":"RECOMMENDED",'
            '"uses_previous_products":false,"clarification_needed":false,"clarification_message":null}'
        )
        with patch(
            "backend.retrieval_systems.query_rewriter.generate_response",
            return_value=payload,
        ) as mock_gemini:
            r1 = rewriter.analyze_query("show headphones catalog", "")
            r2 = rewriter.analyze_query("show  headphones   catalog ", "  ")

        self.assertEqual(r1["intent_type"], "CATALOG_REQUEST")
        self.assertEqual(r1, r2)
        self.assertEqual(mock_gemini.call_count, 1)

    def test_cache_thread_safety(self):
        cache = RetrievalCache(max_size=25, ttl_seconds=60)
        errors = []

        def worker(worker_id: int):
            try:
                for step in range(40):
                    key = RetrievalCache.create_key(
                        f"query {step % 10}",
                        25,
                        "v1",
                        allowed_vector_ids=[worker_id % 3, step % 5],
                    )
                    alias = RetrievalCache.create_repeat_query_key(
                        user_query=f"user query {step % 10}",
                        top_k=25,
                        index_version="v1",
                        intent_type="PRODUCT_SEARCH",
                        allowed_vector_ids=[worker_id % 3, step % 5],
                    )
                    cache.set(key, {"items": [worker_id, step]}, alias_key=alias)
                    val = cache.get(key, alias_key=alias)
                    if val is not None:
                        val["items"].append(-1)
                    if step % 15 == 0:
                        cache.clear()
            except Exception as exc:  # pragma: no cover - test failure guard
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(6)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        self.assertEqual(errors, [])

    def test_logging_records_lifecycle_without_sensitive_data(self):
        records = []

        class _CaptureHandler(logging.Handler):
            def emit(self, record):
                records.append((record.levelno, self.format(record)))

        handler = _CaptureHandler()
        sago_logger.addHandler(handler)
        prev_level = sago_logger.level
        sago_logger.setLevel(logging.INFO)
        app.dependency_overrides[auth_deps.get_current_user] = lambda: {
            "id": 9,
            "email": "secret-user@example.com",
        }
        try:
            # 1) API request logging
            client = TestClient(app)
            resp = client.get("/health")
            self.assertEqual(resp.status_code, 200)

            # 2) Cache HIT / MISS / EXPIRED / CLEAR with short key prefix
            cache = RetrievalCache(max_size=5, ttl_seconds=0.01)
            k = RetrievalCache.create_key("secret-query-text", 10, "v1")
            self.assertIsNone(cache.get(k))
            cache.set(k, {"products": ["secret-product-payload"]})
            self.assertIsNotNone(cache.get(k))
            time.sleep(0.02)
            self.assertIsNone(cache.get(k))
            cache.clear()

            # 3) Gemini success and failure logging with response time
            with patch(
                "backend.llm.llm_client.client.models.generate_content",
                side_effect=[
                    SimpleNamespace(text='{"ok": true}'),
                    ValueError("bad request"),
                ],
            ):
                self.assertEqual(generate_response("prompt secret text"), '{"ok": true}')
                self.assertIsNone(generate_response("prompt secret text"))

            # 4) FAISS search duration logging
            mock_index = MagicMock()
            mock_index.__class__ = __import__("faiss").IndexFlatIP
            mock_index.d = 3
            mock_index.ntotal = 2
            mock_index.search.return_value = (
                np.asarray([[0.95]], dtype=np.float32),
                np.asarray([[0]], dtype=np.int64),
            )
            with patch("faiss.IndexFlatIP", type(mock_index)), patch(
                "faiss.read_index", return_value=mock_index
            ), patch("pathlib.Path.is_file", return_value=True):
                searcher = SemanticSearcher()
                searcher.search([1.0, 0.0, 0.0], top_k=1)

            # 5) QueryProcessor embedding generation & ProductChatbot retrieve lifecycle logging
            from backend.retrieval_systems.query_processor import QueryProcessor
            qp = QueryProcessor.__new__(QueryProcessor)
            qp.model_name = "BAAI/bge-base-en-v1.5"
            qp.query_prefix = "Represent this sentence: "
            qp.device = "cpu"
            qp.model = MagicMock()
            qp.model.encode.return_value = np.ones(768, dtype=np.float32) / np.sqrt(768)
            qp.process_query("secret-query-text")

            with tempfile.TemporaryDirectory() as tmp:
                tmp_path = Path(tmp)
                cb, _ = _build_lightweight_chatbot(tmp_path)
                (tmp_path / "embedding_metadata.jsonl").write_bytes(b"m")
                (tmp_path / "metadata_offsets.npy").write_bytes(b"o")
                with patch("backend.main.INDEX_PATH", tmp_path / "idx.faiss"), patch(
                    "backend.main.DATA_DIR", tmp_path
                ):
                    cb.retrieve("secret-query-text", top_k=5)

            # 6) DB failure logging in HistoryService & AuthService without credentials
            bad_db = MagicMock()
            bad_db.__enter__.return_value = bad_db
            bad_db.scalar.side_effect = OperationalError("stmt", {}, Exception("db down"))
            with patch("history.services.history_service.SessionLocal", return_value=bad_db):
                with self.assertRaises(OperationalError):
                    HistoryService.get_history("sess-1", user_id=9)

            bad_ctx = MagicMock()
            bad_ctx.__enter__.side_effect = OperationalError("stmt", {}, Exception("db down"))
            with patch("backend.auth.service.SessionLocal.begin", return_value=bad_ctx):
                with self.assertRaises(OperationalError):
                    AuthService.login("secret-user@example.com", "SuperSecretPassword123!")

            joined = "\n".join(msg for _, msg in records)
            self.assertIn("API request | method=GET path=/health status=200", joined)
            self.assertIn(f"Retrieval cache MISS | key={k[:12]}", joined)
            self.assertIn(f"Retrieval cache HIT | key={k[:12]}", joined)
            self.assertIn(f"Retrieval cache EXPIRED | key={k[:12]}", joined)
            self.assertIn("Retrieval cache CLEAR |", joined)
            self.assertIn("Retrieval started |", joined)
            self.assertIn("Performance | stage=retrieval_total |", joined)
            self.assertIn("Query embedding generated | dim=768 |", joined)
            self.assertIn("Performance | stage=gemini_attempt |", joined)
            self.assertIn("Performance | stage=gemini_request_total |", joined)
            self.assertIn("status=SUCCESS", joined)
            self.assertIn("duration_ms=", joined)
            self.assertIn("FAISS search completed |", joined)
            self.assertIn("Database operation failed | operation=get_history", joined)
            self.assertIn("Database auth operation failed | operation=login", joined)

            # Sensitive data & raw payloads must never appear in logs.
            self.assertNotIn("SuperSecretPassword123!", joined)
            self.assertNotIn("secret-user@example.com", joined)
            self.assertNotIn("secret-query-text", joined)
            self.assertNotIn("secret-product-payload", joined)
            self.assertNotIn("prompt secret text", joined)
            self.assertNotIn(k, joined)  # Full 64-char hash should not be logged; only 12-char prefix.
        finally:
            app.dependency_overrides.clear()
            sago_logger.removeHandler(handler)
            sago_logger.setLevel(prev_level)

    def test_performance_logs_for_retrieval_hit_miss_and_chat_early_return(self):
        from contextlib import contextmanager

        @contextmanager
        def _capture_sago():
            captured = []

            class _Handler(logging.Handler):
                def emit(self, record):
                    captured.append((record.levelno, self.format(record)))

            handler = _Handler()
            sago_logger.addHandler(handler)
            prev_level = sago_logger.level
            sago_logger.setLevel(logging.INFO)
            try:
                yield captured
            finally:
                sago_logger.removeHandler(handler)
                sago_logger.setLevel(prev_level)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            chatbot, (_, meta_file, off_file) = _build_lightweight_chatbot(tmp_path)
            idx_file = tmp_path / "idx.faiss"
            (tmp_path / "embedding_metadata.jsonl").write_bytes(meta_file.read_bytes())
            (tmp_path / "metadata_offsets.npy").write_bytes(off_file.read_bytes())

            empty_filters = {
                "min_price": None,
                "max_price": None,
                "min_price_inclusive": True,
                "max_price_inclusive": True,
                "min_rating": None,
                "max_rating": None,
                "min_rating_inclusive": True,
                "max_rating_inclusive": True,
            }
            chatbot.query_rewriter.analyze_query.side_effect = [
                {
                    "intent": "NEW_SEARCH",
                    "intent_type": "PRODUCT_SEARCH",
                    "scope_status": "IN_SCOPE",
                    "search_query": "waterproof speaker",
                    "semantic_description": "waterproof bluetooth speaker",
                    "filters": empty_filters,
                    "preferences": [],
                    "ranking_preference": "RECOMMENDED",
                    "uses_previous_products": False,
                    "clarification_needed": False,
                    "clarification_message": None,
                },
                {
                    "intent": "NEW_SEARCH",
                    "intent_type": "PRODUCT_SEARCH",
                    "scope_status": "IN_SCOPE",
                    "search_query": "waterproof speaker",
                    "semantic_description": "waterproof bluetooth speaker",
                    "filters": empty_filters,
                    "preferences": [],
                    "ranking_preference": "RECOMMENDED",
                    "uses_previous_products": False,
                    "clarification_needed": False,
                    "clarification_message": None,
                },
                {
                    "intent": "NEW_SEARCH",
                    "intent_type": "PRODUCT_SEARCH",
                    "scope_status": "OUT_OF_SCOPE",
                    "search_query": "weather today",
                    "semantic_description": "weather today",
                    "filters": empty_filters,
                    "preferences": [],
                    "ranking_preference": "RECOMMENDED",
                    "uses_previous_products": False,
                    "clarification_needed": False,
                    "clarification_message": None,
                },
            ]

            with (
                patch("backend.main.INDEX_PATH", idx_file),
                patch("backend.main.DATA_DIR", tmp_path),
                patch("backend.main.generate_chatbot_response", return_value="Recommended speaker."),
                _capture_sago() as records,
            ):
                # 1) Cache MISS turn
                r_miss = chatbot.chat("find waterproof speaker")
                self.assertEqual(r_miss["cache"]["status"], "MISS")
                miss_logs = "\n".join(msg for _, msg in records)
                records.clear()

                # 2) Cache HIT turn (must skip embedding, FAISS search, and metadata retrieval)
                r_hit = chatbot.chat("find waterproof speaker")
                self.assertEqual(r_hit["cache"]["status"], "HIT")
                hit_logs = "\n".join(msg for _, msg in records)
                records.clear()

                # 3) Early-return OUT_OF_SCOPE turn
                r_early = chatbot.chat("what is the weather today")
                self.assertEqual(r_early["scope_status"], "OUT_OF_SCOPE")
                early_logs = "\n".join(msg for _, msg in records)

            # Assert MISS recorded full retrieval & chat stages.
            for stage_marker in (
                "stage=conversation_history",
                "stage=query_understanding",
                "stage=category_selection",
                "stage=retrieval_cache_lookup",
                "stage=retrieval_embedding",
                "stage=retrieval_faiss_search",
                "stage=retrieval_metadata",
                "stage=retrieval_deduplication",
                "stage=retrieval_context",
                "stage=retrieval_cache_store",
                "stage=retrieval_total",
                "stage=semantic_retrieval",
                "stage=relevance_validation",
                "stage=answerability_validation",
                "stage=ranking_and_context",
                "stage=response_generation",
                "stage=memory_update",
                "stage=chat_total",
            ):
                self.assertIn(stage_marker, miss_logs)

            # Assert cache HIT called embedding, FAISS, and metadata only on MISS (call_count == 1).
            self.assertEqual(chatbot.query_processor.process_query.call_count, 1)
            self.assertEqual(chatbot.semantic_searcher.search.call_count, 1)
            self.assertEqual(chatbot.metadata_retriever.retrieve_metadata.call_count, 1)
            self.assertIn("stage=retrieval_cache_lookup | duration_ms=", hit_logs)
            self.assertIn("status=HIT", hit_logs)
            self.assertIn("stage=retrieval_embedding | duration_ms=0.00 | status=SKIPPED | reason=cache_hit", hit_logs)
            self.assertIn("stage=retrieval_faiss_search | duration_ms=0.00 | status=SKIPPED | reason=cache_hit", hit_logs)
            self.assertIn("stage=retrieval_metadata | duration_ms=0.00 | status=SKIPPED | reason=cache_hit", hit_logs)
            self.assertIn("stage=chat_total |", hit_logs)

            # Assert early return logged skipped stages and chat_total.
            self.assertIn("stage=query_understanding |", early_logs)
            self.assertIn("stage=semantic_retrieval | duration_ms=0.00 | status=SKIPPED | reason=out_of_scope", early_logs)
            self.assertIn("stage=chat_total |", early_logs)
            self.assertIn("status=EARLY_RETURN", early_logs)
            self.assertNotIn("find waterproof speaker", miss_logs)

    def test_performance_logs_for_response_generation_and_concurrent_validators(self):
        from backend.llm.response_generator import generate_chatbot_response

        records = []

        class _Handler(logging.Handler):
            def emit(self, record):
                records.append(self.format(record))

        handler = _Handler()
        sago_logger.addHandler(handler)
        prev_level = sago_logger.level
        sago_logger.setLevel(logging.INFO)

        thread_ids = []
        lock = threading.Lock()
        barrier = threading.Barrier(4, timeout=2.0)

        def _make_validator(field_name):
            def _fn(**kwargs):
                with lock:
                    thread_ids.append(threading.get_ident())
                barrier.wait()
                return SimpleNamespace(**{field_name: True})

            return _fn

        try:
            with (
                patch("backend.llm.response_generator.generate_response", return_value='{"response": "Buy Item A."}'),
                patch("backend.llm.response_generator.verify_groundedness", side_effect=_make_validator("is_grounded")),
                patch("backend.llm.response_generator.verify_semantic_relevance", side_effect=_make_validator("is_relevant")),
                patch("backend.llm.response_generator.verify_output_safety", side_effect=_make_validator("is_safe")),
                patch("backend.llm.response_generator.verify_policy_compliance", side_effect=_make_validator("is_compliant")),
            ):
                ans = generate_chatbot_response(
                    user_query="secret-user-question",
                    product_context="1. Item A\nPrice: $20",
                    products=[{"title": "Item A", "price": "$20", "average_rating": 4.5, "rating_number": 10}],
                )
        finally:
            sago_logger.removeHandler(handler)
            sago_logger.setLevel(prev_level)

        self.assertEqual(ans, "Buy Item A.")
        # All 4 validators reached the barrier simultaneously on distinct worker threads.
        self.assertEqual(len(set(thread_ids)), 4)

        joined = "\n".join(records)
        for expected in (
            "stage=response_comparison_calculation",
            "stage=response_prompt_construction",
            "stage=response_gemini_generation",
            "stage=response_output_validation",
            "stage=response_sensitive_info_validation",
            "validator=GROUNDEDNESS",
            "validator=SEMANTIC RELEVANCE",
            "validator=OUTPUT SAFETY",
            "validator=POLICY COMPLIANCE",
            "stage=response_parallel_validators",
            "stage=response_generation_total",
        ):
            self.assertIn(expected, joined)
        self.assertNotIn("secret-user-question", joined)

    def test_performance_logs_for_answerability_and_relevance_batches(self):
        from backend.retrieval_systems.answerability_validator import AnswerabilityValidator

        validator = AnswerabilityValidator()
        records = []

        class _Handler(logging.Handler):
            def emit(self, record):
                records.append(self.format(record))

        handler = _Handler()
        sago_logger.addHandler(handler)
        prev_level = sago_logger.level
        sago_logger.setLevel(logging.INFO)

        products = [
            {"title": f"Laptop {i}", "description": "Includes 16GB RAM"}
            for i in range(60)
        ]

        batch1_rel = (
            '{"relevant_product_indices": '
            + str(list(range(50)))
            + ', "excluded_products": []}'
        )
        batch2_rel = (
            '{"relevant_product_indices": '
            + str(list(range(50, 60)))
            + ', "excluded_products": []}'
        )
        req_json = (
            '{"is_comparison_query": false, "requested_attributes": '
            '[{"attribute": "ram", "evidence_terms": ["RAM"], '
            '"condition": {"operator": ">=", "value": 16, "unit": "GB"}}]}'
        )
        attr_batches = [
            (
                '{"products": ['
                + ", ".join(
                    f'{{"index": {idx}, "attributes": {{"ram": {{"available": true, "values": [{{"value": 16, "unit": "GB", "evidence": "16GB RAM"}}]}}}}}}'
                    for idx in range(start, min(start + 10, 60))
                )
                + "]}"
            )
            for start in range(0, 60, 10)
        ]

        try:
            with patch(
                "backend.retrieval_systems.answerability_validator.generate_response",
                side_effect=[batch1_rel, batch2_rel, req_json, *attr_batches],
            ):
                rel = validator.validate_product_relevance("16GB RAM laptop", products)
                ans = validator.validate_answerability("16GB RAM laptop", products)
        finally:
            sago_logger.removeHandler(handler)
            sago_logger.setLevel(prev_level)

        self.assertEqual(rel["status"], "SUCCESS")
        self.assertEqual(rel["total_batches"], 2)
        self.assertEqual(ans["status"], "ANSWERABLE")
        joined = "\n".join(records)
        self.assertIn("stage=product_relevance_batch | batch=1/2", joined)
        self.assertIn("stage=product_relevance_batch | batch=2/2", joined)
        self.assertIn("stage=product_relevance_validation |", joined)
        self.assertIn("batches=2", joined)
        self.assertIn("stage=answerability_requirement_extraction |", joined)
        self.assertIn("stage=answerability_attribute_extraction_batch | batch=1/6", joined)
        self.assertIn("stage=answerability_attribute_extraction_batch | batch=6/6", joined)
        self.assertIn("stage=answerability_validation |", joined)
        self.assertIn("batches=6", joined)


if __name__ == "__main__":
    unittest.main()