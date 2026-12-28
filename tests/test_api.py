import pytest

from fastapi.testclient import TestClient

from backend.api.main import app
from backend.api import routes
from backend.auth.dependencies import get_current_user


@pytest.fixture
def client():
    routes.session_memories.clear()
    routes.chatbot = None

    app.dependency_overrides[get_current_user] = lambda: {
        "id": 1,
        "email": "test@example.com"
    }

    with TestClient(app) as test_client:
        yield test_client

    app.dependency_overrides.clear()
    routes.session_memories.clear()
    routes.chatbot = None

class MockChatbot:

    def chat(self, user_query, top_k, memory):

        memory.add_turn(
            user_query,
            "Mock chatbot response."
        )

        return {
            "answer": "Mock chatbot response.",
            "intent": "GENERAL",
            "rewritten_query": user_query
        }


def test_root_endpoint(client):
    response = client.get("/")

    assert response.status_code == 200
    assert response.json()["docs"] == "/docs"
    assert response.json()["health"] == "/health"


def test_health_endpoint(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_chat_endpoint(client, monkeypatch):
    monkeypatch.setattr(
        routes,
        "get_chatbot",
        lambda: MockChatbot()
    )

    response = client.post(
        "/chat",
        json={
            "message": "Find laptops",
            "session_id": "test-session"
        }
    )

    assert response.status_code == 200

    data = response.json()

    assert data["session_id"] == "test-session"
    assert data["user_message"] == "Find laptops"
    assert data["bot_response"] == "Mock chatbot response."
    assert data["intent"] == "GENERAL"
    assert data["rewritten_query"] == "Find laptops"


def test_empty_message_rejected(client):
    response = client.post(
        "/chat",
        json={
            "message": "",
            "session_id": "test-session"
        }
    )

    assert response.status_code == 422


def test_missing_session_id_rejected(client):
    response = client.post(
        "/chat",
        json={
            "message": "Find laptops"
        }
    )

    assert response.status_code == 422


def test_missing_message_rejected(client):
    response = client.post(
        "/chat",
        json={
            "session_id": "test-session"
        }
    )

    assert response.status_code == 422


def test_chat_error_handling(client, monkeypatch):

    def raise_error():
        raise RuntimeError("Test chatbot failure")

    monkeypatch.setattr(
        routes,
        "get_chatbot",
        raise_error
    )

    response = client.post(
        "/chat",
        json={
            "message": "Find laptops",
            "session_id": "error-session"
        }
    )

    assert response.status_code == 500
    assert response.json()["detail"] == "Unable to process your message."


def test_clear_memory_endpoint(client, monkeypatch):
    monkeypatch.setattr(
        routes,
        "get_chatbot",
        lambda: MockChatbot()
    )

    client.post(
        "/chat",
        json={
            "message": "Find laptops",
            "session_id": "clear-session"
        }
    )

    assert routes.get_session_memory("clear-session", user_id=1).get_memory_size() == 1

    response = client.post(
        "/clear",
        json={
            "session_id": "clear-session"
        }
    )

    assert response.status_code == 200
    assert routes.get_session_memory("clear-session", user_id=1).get_memory_size() == 0


def test_clear_nonexistent_session(client):
    response = client.post(
        "/clear",
        json={
            "session_id": "unknown-session"
        }
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "Conversation not found."

def test_sessions_have_independent_memory(client, monkeypatch):
    import uuid

    monkeypatch.setattr(
        routes,
        "get_chatbot",
        lambda: MockChatbot()
    )

    session_a = f"session-A-{uuid.uuid4().hex}"
    session_b = f"session-B-{uuid.uuid4().hex}"

    r_a = client.post(
        "/chat",
        json={
            "message": "Find laptops",
            "session_id": session_a
        }
    )
    r_b = client.post(
        "/chat",
        json={
            "message": "Find speakers",
            "session_id": session_b
        }
    )

    assert r_a.status_code == 200
    assert r_b.status_code == 200

    mem_a = routes.get_session_memory(session_a, user_id=1)
    mem_b = routes.get_session_memory(session_b, user_id=1)

    assert mem_a.get_memory_size() == 1
    assert mem_b.get_memory_size() == 1

    assert mem_a.get_history()[0]["user"] == "Find laptops"
    assert mem_b.get_history()[0]["user"] == "Find speakers"


def test_clear_request_without_session_id(client):
    response = client.post(
        "/clear",
        json={}
    )

    assert response.status_code == 422


def test_cors_configuration(client):
    response = client.options(
        "/chat",
        headers={
            "Origin": "http://localhost:5173",
            "Access-Control-Request-Method": "POST"
        }
    )

    assert response.status_code == 200
    assert (
        response.headers["access-control-allow-origin"]
        == "http://localhost:5173"
    )
