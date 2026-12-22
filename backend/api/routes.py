
from threading import Lock

from fastapi import APIRouter, Depends, HTTPException, Path, Query
from backend.main import ProductChatbot
from backend.memory import ConversationMemory
from backend.auth.dependencies import get_current_user

from backend.api.schemas import (
    ChatRequest,
    ChatResponse,
    ClearMemoryRequest,
    ClearMemoryResponse,
    HealthResponse,
    ConversationTurn,
    ChatHistoryResponse,
    ConversationListResponse,
)

from history.services.history_service import HistoryService

router = APIRouter()

chatbot = None
session_memories = {}
session_lock = Lock()


def get_chatbot():
    global chatbot

    if chatbot is None:
        chatbot = ProductChatbot()

    return chatbot


def get_session_memory(session_id):
    with session_lock:
        if session_id not in session_memories:
            session_memories[session_id] = ConversationMemory(max_turns=5)

        return session_memories[session_id]


@router.get("/health", response_model=HealthResponse)
def health_check():
    return HealthResponse(
        status="healthy",
        message="Product Chatbot API is running.",
    )


@router.post("/chat", response_model=ChatResponse)
def chat(
    request: ChatRequest,
    current_user: dict = Depends(get_current_user),
):
    user_id = current_user["id"]

    try:
        chatbot_engine = get_chatbot()
        memory = get_session_memory(request.session_id)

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
            cache=result.get("cache")
        )

    except PermissionError:
        raise HTTPException(
            status_code=403,
            detail="You do not have access to this conversation.",
        )

    except Exception as error:
        print(f"API Chat Error: {error}")
        raise HTTPException(
            status_code=500,
            detail="Unable to process your message.",
        )


@router.post("/clear", response_model=ClearMemoryResponse)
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
            memory = session_memories.get(request.session_id)

            if memory is not None:
                memory.clear_memory()

        return ClearMemoryResponse(
            session_id=request.session_id,
            message="Conversation history cleared successfully.",
        )

    except HTTPException:
        raise

    except Exception as error:
        print(f"API Clear Error: {error}")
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

        memory = get_session_memory(session_id)
        memory.clear_memory()

        latest_products = []

        for turn in history:
            products = turn.get("products", [])

            memory.add_turn(
                user_message=turn["user"],
                assistant_response=turn["assistant"],
                products=products,
            )

            if products:
                latest_products = products

        memory.set_candidate_products(latest_products)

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

    except HTTPException:
        raise

    except Exception as error:
        print(f"API History Error: {error}")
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
