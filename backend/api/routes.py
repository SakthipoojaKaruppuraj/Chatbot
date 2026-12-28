import os
import time
from collections import OrderedDict
from threading import Lock

from fastapi import APIRouter, Depends, HTTPException, Path, Query, Response, status
from sqlalchemy import text

from backend.api.rate_limiter import rate_limit
from backend.api.schemas import (
    ChatHistoryResponse,
    ChatRequest,
    ChatResponse,
    ClearAllHistoryResponse,
    ClearMemoryRequest,
    ClearMemoryResponse,
    ConversationListResponse,
    ConversationTurn,
    HealthResponse,
)
from backend.auth.dependencies import get_current_user
from backend.config import logger
from backend.main import ProductChatbot
from backend.memory import ConversationMemory
from history.database.connection import SessionLocal
from history.services.history_service import HistoryService

router = APIRouter()

chatbot = None
_chatbot_lock = Lock()

# Bounded per-process session memory store keyed by (user_id, session_id).
SESSION_MEMORY_MAX_ENTRIES = int(os.getenv("SESSION_MEMORY_MAX_ENTRIES", "500"))
SESSION_MEMORY_TTL_SECONDS = int(os.getenv("SESSION_MEMORY_TTL_SECONDS", "3600"))
session_memories: OrderedDict[tuple[int, str], tuple[float, ConversationMemory]] = OrderedDict()
session_lock = Lock()

chat_rate_limiter = rate_limit(
    scope="chat",
    limit_env="RATE_LIMIT_CHAT_REQUESTS",
    default_limit=30,
    window_env="RATE_LIMIT_CHAT_WINDOW_SECONDS",
    default_window=60,
)


def get_chatbot():
    global chatbot

    if chatbot is None:
        with _chatbot_lock:
            if chatbot is None:
                chatbot = ProductChatbot()

    return chatbot


def get_session_memory(session_id: str, user_id: int) -> ConversationMemory:
    key = (user_id, session_id)
    now = time.monotonic()

    with session_lock:
        expired_keys = [
            existing_key
            for existing_key, (last_accessed, _) in session_memories.items()
            if now - last_accessed >= SESSION_MEMORY_TTL_SECONDS
        ]
        for existing_key in expired_keys:
            del session_memories[existing_key]

        entry = session_memories.get(key)
        if entry is None:
            memory = ConversationMemory(max_turns=5)
            session_memories[key] = (now, memory)
        else:
            _, memory = entry
            session_memories[key] = (now, memory)
            session_memories.move_to_end(key)

        while len(session_memories) > SESSION_MEMORY_MAX_ENTRIES:
            session_memories.popitem(last=False)

        return memory


def _check_database_ready() -> bool:
    try:
        with SessionLocal() as db:
            db.execute(text("SELECT 1"))
        return True
    except Exception as error:
        logger.error("Readiness database check failed (%s)", type(error).__name__)
        return False


@router.get("/health", response_model=HealthResponse)
@router.get("/health/live", response_model=HealthResponse)
def health_check():
    return HealthResponse(
        status="healthy",
        message="Product Chatbot API is running.",
    )


@router.get("/health/ready", response_model=HealthResponse)
def readiness_check(response: Response):
    db_ok = _check_database_ready()
    chatbot_loaded = chatbot is not None
    details = {
        "database": "up" if db_ok else "down",
        "chatbot_initialized": chatbot_loaded,
    }

    if not db_ok:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        return HealthResponse(
            status="unhealthy",
            message="Required database dependency is unavailable.",
            details=details,
        )

    return HealthResponse(
        status="ready",
        message="All required dependencies are available.",
        details=details,
    )


@router.post(
    "/chat",
    response_model=ChatResponse,
    dependencies=[Depends(chat_rate_limiter)],
)
def chat(
    request: ChatRequest,
    current_user: dict = Depends(get_current_user),
):
    user_id = current_user["id"]
    memory = None
    memory_snapshot = None

    try:
        conversation_exists = HistoryService.verify_conversation_access(
            session_id=request.session_id,
            user_id=user_id,
            owner_id=request.owner_id,
        )

        chatbot_engine = get_chatbot()
        memory = get_session_memory(request.session_id, user_id=user_id)

        if conversation_exists and memory.get_memory_size() == 0:
            persisted_history = HistoryService.get_history(
                session_id=request.session_id,
                user_id=user_id,
            )
            if persisted_history:
                memory.hydrate_from_history(persisted_history)

        memory_snapshot = memory.snapshot()

        result = chatbot_engine.chat(
            user_query=request.message,
            top_k=5,
            memory=memory,
        )

        HistoryService.save_turn(
            session_id=request.session_id,
            user_message=request.message,
            assistant_message=result["answer"],
            user_id=user_id,
            owner_id=request.owner_id,
            products=result.get("products", []),
        )

        return ChatResponse(
            session_id=request.session_id,
            user_message=request.message,
            bot_response=result["answer"],
            intent=result["intent"],
            rewritten_query=result["rewritten_query"],
            cache=result.get("cache"),
        )

    except PermissionError:
        if memory is not None and memory_snapshot is not None:
            memory.restore_snapshot(memory_snapshot)
        raise HTTPException(
            status_code=403,
            detail="You do not have access to this conversation.",
        )

    except Exception as error:
        if memory is not None and memory_snapshot is not None:
            memory.restore_snapshot(memory_snapshot)
        logger.error("API Chat Error (%s)", type(error).__name__)
        raise HTTPException(
            status_code=500,
            detail="Unable to process your message.",
        )


@router.post("/clear", response_model=ClearMemoryResponse)
@router.post("/clear-memory", response_model=ClearMemoryResponse)
def clear_memory(
    request: ClearMemoryRequest,
    current_user: dict = Depends(get_current_user),
):
    user_id = current_user["id"]

    try:
        cleared = HistoryService.clear_history(
            request.session_id,
            user_id=user_id,
        )

        if not cleared:
            raise HTTPException(
                status_code=404,
                detail="Conversation not found.",
            )

        with session_lock:
            entry = session_memories.get((user_id, request.session_id))
            if entry is not None:
                entry[1].clear_memory()

        return ClearMemoryResponse(
            session_id=request.session_id,
            message="Conversation history cleared successfully.",
        )

    except PermissionError:
        raise HTTPException(
            status_code=403,
            detail="You do not have access to this conversation.",
        )

    except HTTPException:
        raise

    except Exception as error:
        logger.error("API Clear Error (%s)", type(error).__name__)
        raise HTTPException(
            status_code=500,
            detail="Unable to clear conversation history.",
        )


@router.get("/history/{session_id}", response_model=ChatHistoryResponse)
def get_chat_history(
    session_id: str = Path(
        ...,
        min_length=1,
        max_length=128,
        pattern=r"^[A-Za-z0-9_-]+$"
    ),
    current_user: dict = Depends(get_current_user),
):
    user_id = current_user["id"]

    try:
        history = HistoryService.get_history(
            session_id,
            user_id=user_id,
        )

        memory = get_session_memory(session_id, user_id=user_id)
        memory.hydrate_from_history(history)

        conversation = [
            ConversationTurn(
                user=turn["user"],
                assistant=turn["assistant"],
                products=turn.get("products", []),
            )
            for turn in history
        ]

        return ChatHistoryResponse(
            session_id=session_id,
            history=conversation,
            total_turns=len(conversation),
        )

    except PermissionError:
        raise HTTPException(
            status_code=403,
            detail="You do not have access to this conversation.",
        )

    except HTTPException:
        raise

    except Exception as error:
        logger.error("API History Error (%s)", type(error).__name__)
        raise HTTPException(
            status_code=500,
            detail="Unable to retrieve conversation history.",
        )


@router.get("/conversations", response_model=ConversationListResponse)
def get_conversations(
    limit: int = Query(default=50, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    current_user: dict = Depends(get_current_user),
):
    user_id = current_user["id"]

    result = HistoryService.list_conversations(
        user_id=user_id,
        limit=limit,
        offset=offset,
    )

    return ConversationListResponse(**result)


@router.post("/conversations/clear", response_model=ClearAllHistoryResponse)
def clear_all_history(
    current_user: dict = Depends(get_current_user),
):
    """Clear all persisted conversations and in-memory sessions for the signed-in user."""
    user_id = current_user["id"]

    try:
        deleted_count = HistoryService.clear_all_history(user_id=user_id)

        with session_lock:
            keys_to_remove = [
                key for key in session_memories if key[0] == user_id
            ]
            for key in keys_to_remove:
                del session_memories[key]

        return ClearAllHistoryResponse(
            deleted_conversations=deleted_count,
            message="All conversation history cleared successfully.",
        )

    except Exception as error:
        logger.error("API Clear All History Error (%s)", type(error).__name__)
        raise HTTPException(
            status_code=500,
            detail="Unable to clear conversation history.",
        )
