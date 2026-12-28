import importlib
import json
import os
import threading
import unittest
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient
from google.genai import errors as genai_errors
import pandas as pd
from sqlalchemy.exc import IntegrityError

from backend.api import rate_limiter, routes
from backend.api.main import app
from backend.auth import dependencies as auth_deps
from backend.auth import routes as auth_routes
from backend.auth.service import AuthService
from backend.config import get_cors_origins, get_gemini_model, get_gemini_timeout_ms
from backend.llm.comparison_engine import ProductComparisonEngine
from backend.llm.llm_client import generate_response
from backend.llm.output_validator import validate_llm_output
from backend.llm.response_generator import generate_chatbot_response
from backend.main import ProductChatbot
from backend.memory import ConversationMemory
from backend.retrieval_systems.answerability_validator import (
    AnswerabilityValidator,
)
from backend.retrieval_systems.query_processor import QueryProcessor
from backend.retrieval_systems.structured_retriever import StructuredRetriever
from history.repositories.history_repository import HistoryRepository
from history.services.history_service import HistoryService


def _reset_api_state():
    app.dependency_overrides.clear()
    with routes.session_lock:
        routes.session_memories.clear()
    routes.chatbot = None
    rate_limiter.reset_rate_limiter()


class _FakeChatbot:
    def chat(self, user_query, top_k=5, memory=None):
        memory.add_turn(user_query, f"Answer: {user_query}", products=[{"title": "Item"}])
        return {
            "answer": f"Answer: {user_query}",
            "intent": "NEW_SEARCH",
            "rewritten_query": user_query,
            "products": [{"title": "Item"}],
            "cache": {"status": "MISS"},
        }


class TestBatch4Security4A(unittest.TestCase):

    def setUp(self):
        _reset_api_state()
        self.current_user = {"id": 1, "email": "user1@example.com"}
        app.dependency_overrides[auth_deps.get_current_user] = (
            lambda: self.current_user
        )
        self.client = TestClient(app)

    def tearDown(self):
        _reset_api_state()

    def test_cross_user_chat_history_and_clear_isolation_preserves_memory(self):
        mem_store = {}
        owners = {}

        def fake_verify(session_id, user_id, owner_id=None):
            if session_id not in owners:
                return False
            if owners[session_id] != user_id:
                raise PermissionError("Forbidden")
            return True

        def fake_save_turn(
            session_id,
            user_message,
            assistant_message,
            user_id,
            owner_id=None,
            products=None,
        ):
            if session_id in owners and owners[session_id] != user_id:
                raise PermissionError("Forbidden")
            owners[session_id] = user_id
            mem_store.setdefault(session_id, []).append({
                "user": user_message,
                "assistant": assistant_message,
                "products": products or [],
            })

        def fake_get_history(session_id, user_id):
            if session_id not in owners:
                return []
            if owners[session_id] != user_id:
                raise PermissionError("Forbidden")
            return list(mem_store[session_id])

        def fake_clear(session_id, user_id):
            if session_id not in owners:
                return False
            if owners[session_id] != user_id:
                raise PermissionError("Forbidden")
            mem_store[session_id] = []
            return True

        with (
            patch.object(routes, "get_chatbot", return_value=_FakeChatbot()),
            patch.object(HistoryService, "verify_conversation_access", side_effect=fake_verify),
            patch.object(HistoryService, "save_turn", side_effect=fake_save_turn),
            patch.object(HistoryService, "get_history", side_effect=fake_get_history),
            patch.object(HistoryService, "clear_history", side_effect=fake_clear),
        ):
            # User 1 sends message
            r1 = self.client.post(
                "/chat",
                json={"message": "Find laptops", "session_id": "shared-sess-1"},
            )
            self.assertEqual(r1.status_code, 200)
            user1_memory = routes.get_session_memory("shared-sess-1", user_id=1)
            self.assertEqual(user1_memory.get_memory_size(), 1)

            # Switch to User 2 trying to hijack User 1's session
            self.current_user = {"id": 2, "email": "user2@example.com"}

            r_chat_b = self.client.post(
                "/chat",
                json={"message": "Steal context", "session_id": "shared-sess-1"},
            )
            self.assertEqual(r_chat_b.status_code, 403)

            r_hist_b = self.client.get("/history/shared-sess-1")
            self.assertEqual(r_hist_b.status_code, 403)

            r_clear_b = self.client.post("/clear", json={"session_id": "shared-sess-1"})
            self.assertEqual(r_clear_b.status_code, 403)

            r_clear_alias_b = self.client.post(
                "/clear-memory", json={"session_id": "shared-sess-1"}
            )
            self.assertEqual(r_clear_alias_b.status_code, 403)

            # User 1's memory and DB turns remain completely intact
            self.assertEqual(user1_memory.get_memory_size(), 1)
            self.assertEqual(user1_memory.get_history()[0]["user"], "Find laptops")
            self.assertEqual(len(mem_store["shared-sess-1"]), 1)

    def test_clear_all_conversations_isolates_users_and_handles_empty(self):
        user1_mem_a = routes.get_session_memory("u1-a", user_id=1)
        user1_mem_b = routes.get_session_memory("u1-b", user_id=1)
        user2_mem = routes.get_session_memory("u2-a", user_id=2)
        user1_mem_a.add_turn("q1", "a1")
        user1_mem_b.add_turn("q2", "a2")
        user2_mem.add_turn("q3", "a3")

        with patch.object(
            HistoryService,
            "clear_all_history",
            side_effect=[2, 0],
        ) as mock_clear_all:
            self.current_user = {"id": 1, "email": "user1@example.com"}
            r_first = self.client.post("/conversations/clear")
            self.assertEqual(r_first.status_code, 200)
            self.assertEqual(r_first.json()["deleted_conversations"], 2)

            # Empty / unsaved session still returns 200 cleanly (no 404).
            r_second = self.client.post("/conversations/clear")
            self.assertEqual(r_second.status_code, 200)
            self.assertEqual(r_second.json()["deleted_conversations"], 0)

        self.assertEqual(mock_clear_all.call_count, 2)
        with routes.session_lock:
            self.assertNotIn((1, "u1-a"), routes.session_memories)
            self.assertNotIn((1, "u1-b"), routes.session_memories)
            self.assertIn((2, "u2-a"), routes.session_memories)
        self.assertEqual(user2_mem.get_memory_size(), 1)

    def test_oversized_and_invalid_owner_id_rejected_with_422(self):
        for bad_owner in ("x" * 65, "   ", "bad$owner"):
            with self.subTest(bad_owner=bad_owner):
                r_chat = self.client.post(
                    "/chat",
                    json={
                        "message": "Find speakers",
                        "session_id": "sess-owner",
                        "owner_id": bad_owner,
                    },
                )
                self.assertEqual(r_chat.status_code, 422)

                r_clear = self.client.post(
                    "/clear",
                    json={"session_id": "sess-owner", "owner_id": bad_owner},
                )
                self.assertEqual(r_clear.status_code, 422)

    def test_rate_limiting_returns_429_for_auth_and_chat(self):
        with (
            patch.dict(
                os.environ,
                {
                    "RATE_LIMIT_ENABLED": "true",
                    "RATE_LIMIT_AUTH_REQUESTS": "2",
                    "RATE_LIMIT_AUTH_WINDOW_SECONDS": "60",
                    "RATE_LIMIT_CHAT_REQUESTS": "2",
                    "RATE_LIMIT_CHAT_WINDOW_SECONDS": "60",
                },
            ),
            patch("backend.auth.routes.AuthService.login", side_effect=ValueError("bad")),
            patch.object(routes, "get_chatbot", return_value=_FakeChatbot()),
            patch.object(HistoryService, "verify_conversation_access", return_value=False),
            patch.object(HistoryService, "save_turn"),
        ):
            rate_limiter.reset_rate_limiter()
            self.assertEqual(
                self.client.post("/auth/login", json={"email": "a@b.com", "password": "p"}).status_code,
                401,
            )
            self.assertEqual(
                self.client.post("/auth/login", json={"email": "a@b.com", "password": "p"}).status_code,
                401,
            )
            r_auth_limited = self.client.post(
                "/auth/login", json={"email": "a@b.com", "password": "p"}
            )
            self.assertEqual(r_auth_limited.status_code, 429)
            self.assertIn("Retry-After", r_auth_limited.headers)

            self.assertEqual(
                self.client.post("/chat", json={"message": "hi", "session_id": "s1"}).status_code,
                200,
            )
            self.assertEqual(
                self.client.post("/chat", json={"message": "hi2", "session_id": "s1"}).status_code,
                200,
            )
            r_chat_limited = self.client.post(
                "/chat", json={"message": "hi3", "session_id": "s1"}
            )
            self.assertEqual(r_chat_limited.status_code, 429)

    def test_refresh_token_replay_revokes_active_user_tokens(self):
        now = datetime.now(timezone.utc)
        replayed = SimpleNamespace(
            user_id=7,
            revoked_at=now - timedelta(minutes=5),
            expires_at=now + timedelta(days=5),
        )
        active_1 = SimpleNamespace(user_id=7, revoked_at=None)
        active_2 = SimpleNamespace(user_id=7, revoked_at=None)

        fake_db = MagicMock()
        fake_db.scalar.return_value = replayed
        fake_db.scalars.return_value.all.return_value = [active_1, active_2]
        committed = {"count": 0}

        @contextmanager
        def fake_begin():
            yield fake_db
            committed["count"] += 1

        with patch("backend.auth.service.SessionLocal.begin", side_effect=fake_begin):
            with self.assertRaises(ValueError):
                AuthService.refresh("replayed-raw-token")

        self.assertEqual(committed["count"], 1)
        self.assertIsNotNone(active_1.revoked_at)
        self.assertIsNotNone(active_2.revoked_at)

    def test_production_env_configuration_cors_jwt_and_cookie_secure(self):
        with patch.dict(
            os.environ,
            {
                "APP_ENV": "production",
                "CORS_ORIGINS": "https://app.sago.ai, https://admin.sago.ai",
                "GEMINI_MODEL": "gemini-2.5-flash",
                "GEMINI_TIMEOUT_MS": "15000",
                "JWT_SECRET_KEY": "short-secret",
            },
            clear=False,
        ):
            self.assertEqual(
                get_cors_origins(),
                ["https://app.sago.ai", "https://admin.sago.ai"],
            )
            self.assertEqual(get_gemini_model(), "gemini-2.5-flash")
            self.assertEqual(get_gemini_timeout_ms(), 15000)
            self.assertTrue(auth_routes._is_cookie_secure())

            with self.assertRaises(RuntimeError):
                import backend.auth.security as sec_mod
                importlib.reload(sec_mod)

        # Reload security module cleanly with valid env after assertion
        with patch.dict(
            os.environ,
            {
                "APP_ENV": "development",
                "JWT_SECRET_KEY": "x" * 40,
            },
            clear=False,
        ):
            import backend.auth.security as sec_mod
            importlib.reload(sec_mod)


class TestBatch4Reliability4B(unittest.TestCase):

    def setUp(self):
        _reset_api_state()

    def tearDown(self):
        _reset_api_state()

    def test_concurrent_get_chatbot_initializes_once(self):
        init_calls = []
        gate = threading.Event()

        def slow_init():
            gate.wait(timeout=1.0)
            init_calls.append(1)
            return _FakeChatbot()

        with patch.object(routes, "ProductChatbot", side_effect=slow_init):
            results = []
            threads = [
                threading.Thread(target=lambda: results.append(routes.get_chatbot()))
                for _ in range(6)
            ]
            for t in threads:
                t.start()
            gate.set()
            for t in threads:
                t.join()

        self.assertEqual(len(init_calls), 1)
        self.assertEqual(len(results), 6)
        self.assertTrue(all(item is results[0] for item in results))

    def test_failed_db_save_rolls_back_memory_snapshot(self):
        app.dependency_overrides[auth_deps.get_current_user] = (
            lambda: {"id": 11, "email": "u11@example.com"}
        )
        client = TestClient(app)

        with (
            patch.object(routes, "get_chatbot", return_value=_FakeChatbot()),
            patch.object(HistoryService, "verify_conversation_access", return_value=False),
            patch.object(HistoryService, "save_turn", side_effect=RuntimeError("DB down")),
        ):
            resp = client.post(
                "/chat",
                json={"message": "Find laptops", "session_id": "rollback-sess"},
            )
            self.assertEqual(resp.status_code, 500)

        memory = routes.get_session_memory("rollback-sess", user_id=11)
        self.assertEqual(memory.get_memory_size(), 0)
        self.assertEqual(memory.get_latest_products(), [])

    def test_concurrent_same_session_creation_recovers_from_integrity_error(self):
        existing = SimpleNamespace(user_id=5, owner_id="own1")
        fake_db = MagicMock()
        fake_db.scalar.side_effect = [None, existing]

        @contextmanager
        def failing_nested():
            yield
            raise IntegrityError("stmt", "params", Exception("duplicate key"))

        fake_db.begin_nested.side_effect = failing_nested

        conv = HistoryRepository.get_or_create_conversation(
            db=fake_db,
            session_id="race-sess",
            user_id=5,
            owner_id="own1",
        )
        self.assertIs(conv, existing)

    def test_gemini_client_timeout_and_retry_only_on_transient_errors(self):
        # Permanent 400 ClientError must fail fast without retrying/sleeping
        perm_err = genai_errors.ClientError(400, {"error": {"message": "bad request"}})
        with (
            patch("backend.llm.llm_client.client.models.generate_content", side_effect=perm_err) as mock_gen,
            patch("backend.llm.llm_client.time.sleep") as mock_sleep,
        ):
            self.assertIsNone(generate_response("Hello"))
            self.assertEqual(mock_gen.call_count, 1)
            mock_sleep.assert_not_called()

        # Transient TimeoutError retries and succeeds when recovered
        with (
            patch(
                "backend.llm.llm_client.client.models.generate_content",
                side_effect=[TimeoutError("read timed out"), MagicMock(text='{"ok": true}')],
            ) as mock_gen,
            patch("backend.llm.llm_client.time.sleep") as mock_sleep,
        ):
            res = generate_response("Hello")
            self.assertEqual(res, '{"ok": true}')
            self.assertEqual(mock_gen.call_count, 2)
            mock_sleep.assert_called_once()

    def test_query_processor_cpu_fallback_when_mps_and_cuda_unavailable(self):
        fake_model = MagicMock()
        with (
            patch.dict(os.environ, {"EMBEDDING_DEVICE": "mps"}),
            patch("backend.retrieval_systems.query_processor.torch.cuda.is_available", return_value=False),
            patch(
                "backend.retrieval_systems.query_processor.torch.backends",
                SimpleNamespace(mps=SimpleNamespace(is_available=lambda: False)),
            ),
            patch(
                "backend.retrieval_systems.query_processor.SentenceTransformer",
                return_value=fake_model,
            ) as mock_st,
        ):
            qp = QueryProcessor()
            self.assertEqual(qp.device, "cpu")
            mock_st.assert_called_once_with("BAAI/bge-base-en-v1.5", device="cpu")

    def test_currency_parsing_consistent_in_structured_retriever_and_comparison_engine(
        self,
    ):
        df = pd.DataFrame([
            {
                "parent_asin": "P1",
                "title": "Dollar Item",
                "main_category": "Audio",
                "average_rating": 4.7,
                "rating_number": 50,
                "price": "$29.99",
                "store": "B1",
                "categories": "Audio",
                "total_interactions": 10,
                "unique_users": 5,
                "average_rating_given": 4.5,
                "rating_variability": 0.2,
                "active_years": 2,
                "first_interaction": "2022",
                "latest_interaction": "2024",
            },
            {
                "parent_asin": "P2",
                "title": "Comma Dollar Item",
                "main_category": "Computers",
                "average_rating": 4.8,
                "rating_number": 100,
                "price": "$1,299.00",
                "store": "B2",
                "categories": "Laptops",
                "total_interactions": 20,
                "unique_users": 10,
                "average_rating_given": 4.6,
                "rating_variability": 0.1,
                "active_years": 3,
                "first_interaction": "2021",
                "latest_interaction": "2024",
            },
            {
                "parent_asin": "P3",
                "title": "Invalid Price Item",
                "main_category": "Audio",
                "average_rating": 4.1,
                "rating_number": 15,
                "price": "NaN",
                "store": "B3",
                "categories": "Audio",
                "total_interactions": 5,
                "unique_users": 2,
                "average_rating_given": 4.0,
                "rating_variability": 0.3,
                "active_years": 1,
                "first_interaction": "2023",
                "latest_interaction": "2024",
            },
        ])

        retriever = StructuredRetriever.__new__(StructuredRetriever)
        retriever.df = df
        retriever._asin_index = None
        retriever._indexed_df_id = None
        retriever._indexed_df_len = None
        retriever._build_asin_index()

        filtered = retriever.filter_products(min_price=20.0, max_price=1500.0)
        self.assertEqual([p["parent_asin"] for p in filtered["products"]], ["P1", "P2"])

        by_id = retriever.filter_products(product_ids=["P2"], min_price=1000.0)
        self.assertEqual([p["parent_asin"] for p in by_id["products"]], ["P2"])

        engine = ProductComparisonEngine()
        cmp_res = engine.compare_products([
            {"title": "Rupee", "price": "₹49.99", "average_rating": 4.5, "rating_number": 10},
            {"title": "Euro", "price": "€29.99", "average_rating": 4.4, "rating_number": 12},
            {"title": "Bad", "price": True, "average_rating": 4.0, "rating_number": 5},
            {"title": "Neg", "price": "-10.00", "average_rating": 4.0, "rating_number": 5},
        ])
        self.assertEqual(cmp_res["lowest_price"][0]["title"], "Euro")
        self.assertIsNone(cmp_res["products"][2]["price"])
        self.assertIsNone(cmp_res["products"][3]["price"])

    @patch("backend.retrieval_systems.answerability_validator.generate_response")
    def test_extract_product_attributes_prompt_removed_outdated_rule15(
        self, mock_gen
    ):
        mock_gen.return_value = json.dumps({"products": [{"index": 0, "attributes": {}}]})
        validator = AnswerabilityValidator()

        validator._extract_product_attributes(
            [{"title": "Laptop"}],
            [{"attribute": "ram", "evidence_terms": ["RAM"], "condition": None}],
        )
        ext_prompt = mock_gen.call_args[0][0]
        self.assertNotIn("is_comparison_query", ext_prompt)

    def test_json_code_fence_validation_preserves_strict_pydantic(self):
        fenced = '```json\n{"response": "Hello world"}\n```'
        self.assertEqual(validate_llm_output(fenced), "Hello world")


class TestBatch4PerformanceAndReadiness4C(unittest.TestCase):

    def setUp(self):
        _reset_api_state()

    def tearDown(self):
        _reset_api_state()

    def test_format_product_entries_bounds_large_context(self):
        huge_products = [
            {
                "parent_asin": f"B{i:03d}",
                "title": f"Product {i}",
                "main_category": "Electronics",
                "average_rating": 4.5,
                "rating_number": 100,
                "price": "99.99",
                "store": "Brand",
                "description": "Long description word " * 300,
                "features": ["Feature detail " * 50],
            }
            for i in range(20)
        ]

        formatted = ProductChatbot._format_product_entries(huge_products)
        self.assertLessEqual(len(formatted), 26000)
        self.assertIn("Product 0", formatted)
        self.assertIn("Product 19", formatted)

    def test_concurrent_post_generation_validators_fail_closed(self):
        with (
            patch(
                "backend.llm.response_generator.generate_response",
                return_value='{"response": "Product X is available."}',
            ),
            patch(
                "backend.llm.response_generator.verify_groundedness",
                return_value=SimpleNamespace(is_grounded=True, unsupported_claims=[], reason="ok"),
            ),
            patch(
                "backend.llm.response_generator.verify_semantic_relevance",
                return_value=SimpleNamespace(is_relevant=True, relevance_issues=[], reason="ok"),
            ),
            patch(
                "backend.llm.response_generator.verify_output_safety",
                side_effect=RuntimeError("safety timeout"),
            ),
            patch(
                "backend.llm.response_generator.verify_policy_compliance",
                return_value=SimpleNamespace(is_compliant=True, policy_violations=[], reason="ok"),
            ),
        ):
            res = generate_chatbot_response("Show Product X", "1. Product X")
            self.assertEqual(
                res,
                "Sorry, I couldn't generate a response. Please try again.",
            )

    def test_readiness_endpoint_returns_503_when_db_unavailable_and_200_when_ok(self):
        client = TestClient(app)

        with patch.object(routes, "_check_database_ready", return_value=False):
            r_down = client.get("/health/ready")
            self.assertEqual(r_down.status_code, 503)
            self.assertEqual(r_down.json()["status"], "unhealthy")

        with patch.object(routes, "_check_database_ready", return_value=True):
            r_up = client.get("/health/ready")
            self.assertEqual(r_up.status_code, 200)
            self.assertEqual(r_up.json()["status"], "ready")


if __name__ == "__main__":
    unittest.main()
