
import pytest
from pydantic import ValidationError

from backend.api.schemas import (
    ChatRequest,
    ClearMemoryRequest,
    RegisterRequest,
    LoginRequest,
)


# Chat request validation

def test_valid_chat_request():
    request = ChatRequest(
        message="Find laptops",
        session_id="sago_1234567890123_abc123"
    )
    assert request.message == "Find laptops"


@pytest.mark.parametrize("message", ["", "   ", "\n\t"])
def test_invalid_chat_message(message):
    with pytest.raises(ValidationError):
        ChatRequest(message=message, session_id="valid-session")


def test_chat_message_max_length():
    with pytest.raises(ValidationError):
        ChatRequest(message="a" * 2001, session_id="valid-session")


def test_chat_message_accepts_max_length():
    request = ChatRequest(
        message="a" * 2000,
        session_id="valid-session"
    )
    assert len(request.message) == 2000


def test_chat_message_rejects_non_string():
    with pytest.raises(ValidationError):
        ChatRequest(message=123, session_id="valid-session")


# Session ID validation

@pytest.mark.parametrize(
    "session_id",
    ["invalid session", "session@123", "session/123", "session.123", "   "]
)
def test_invalid_chat_session_id(session_id):
    with pytest.raises(ValidationError):
        ChatRequest(message="Find laptops", session_id=session_id)


def test_session_id_max_length():
    with pytest.raises(ValidationError):
        ChatRequest(message="Find laptops", session_id="a" * 129)


def test_session_id_accepts_legacy_format():
    request = ChatRequest(
        message="Find laptops",
        session_id="session_A"
    )
    assert request.session_id == "session_A"


# Clear-memory request validation

def test_valid_clear_memory_request():
    request = ClearMemoryRequest(session_id="session_A")
    assert request.session_id == "session_A"


@pytest.mark.parametrize(
    "session_id",
    ["", "   ", "invalid session", "session@123", "a" * 129]
)
def test_invalid_clear_memory_session_id(session_id):
    with pytest.raises(ValidationError):
        ClearMemoryRequest(session_id=session_id)


# Registration validation

def test_valid_registration_request():
    request = RegisterRequest(
        email="user@example.com",
        password="password123"
    )
    assert request.email == "user@example.com"


@pytest.mark.parametrize(
    "email",
    ["invalid-email", "user@", "@example.com", ""]
)
def test_invalid_registration_email(email):
    with pytest.raises(ValidationError):
        RegisterRequest(email=email, password="password123")


@pytest.mark.parametrize(
    "password",
    ["", "       ", "short", "a" * 129]
)
def test_invalid_registration_password(password):
    with pytest.raises(ValidationError):
        RegisterRequest(email="user@example.com", password=password)


def test_registration_password_accepts_max_length():
    request = RegisterRequest(
        email="user@example.com",
        password="a" * 128
    )
    assert len(request.password) == 128


# Login validation

def test_valid_login_request():
    request = LoginRequest(
        email="user@example.com",
        password="password123"
    )
    assert request.password == "password123"


@pytest.mark.parametrize(
    "email",
    ["invalid-email", "user@", ""]
)
def test_invalid_login_email(email):
    with pytest.raises(ValidationError):
        LoginRequest(email=email, password="password123")


@pytest.mark.parametrize(
    "password",
    ["", "       ", "a" * 129]
)
def test_invalid_login_password(password):
    with pytest.raises(ValidationError):
        LoginRequest(email="user@example.com", password=password)


def test_login_password_rejects_non_string():
    with pytest.raises(ValidationError):
        LoginRequest(email="user@example.com", password=123)
