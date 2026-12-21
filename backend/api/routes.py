
from fastapi import APIRouter, HTTPException
from threading import Lock

from backend.main import ProductChatbot
from backend.memory import ConversationMemory

from backend.api.schemas import (
    ChatRequest,
    ChatResponse,
    ClearMemoryRequest,
    ClearMemoryResponse,
    HealthResponse
)

from backend.api.schemas import (
    ConversationTurn,
    ChatHistoryResponse
)


router = APIRouter()

# Initialize the chatbot engine only once.
chatbot = None

# Store independent conversation memories.
session_memories = {}

# Protect session creation and memory updates.
session_lock = Lock()


def get_chatbot():
    """
    Initialize and return the shared chatbot engine.
    """

    global chatbot

    if chatbot is None:
        chatbot = ProductChatbot()

    return chatbot


def get_session_memory(session_id):
    """
    Retrieve or create memory for a session.
    """

    with session_lock:

        if session_id not in session_memories:
            session_memories[session_id] = ConversationMemory(
                max_turns=5
            )

        return session_memories[session_id]


@router.get(
    "/health",
    response_model=HealthResponse
)
def health_check():

    return HealthResponse(
        status="healthy",
        message="Product Chatbot API is running."
    )


@router.post(
    "/chat",
    response_model=ChatResponse
)
def chat(request: ChatRequest):

    try:

        chatbot_engine = get_chatbot()

        memory = get_session_memory(
            request.session_id
        )

        result = chatbot_engine.chat(
            user_query=request.message,
            top_k=5,
            memory=memory
        )

        return ChatResponse(
            session_id=request.session_id,
            user_message=request.message,
            bot_response=result["answer"],
            intent=result["intent"],
            rewritten_query=result["rewritten_query"]
        )

    except Exception as error:

        print(f"API Chat Error: {error}")

        raise HTTPException(
            status_code=500,
            detail="Unable to process your message."
        )


@router.post(
    "/clear",
    response_model=ClearMemoryResponse
)
def clear_memory(request: ClearMemoryRequest):

    with session_lock:

        memory = session_memories.get(
            request.session_id
        )

        if memory is not None:
            memory.clear_memory()

    return ClearMemoryResponse(
        session_id=request.session_id,
        message="Conversation memory cleared successfully."
    )

@router.get(
    "/history/{session_id}",
    response_model=ChatHistoryResponse
)
def get_chat_history(session_id: str):

    with session_lock:

        memory = session_memories.get(session_id)

        if memory is None:
            return ChatHistoryResponse(
                session_id=session_id,
                history=[],
                total_turns=0
            )

        history = memory.get_history()

    conversation = [
        ConversationTurn(
            user=turn["user"],
            assistant=turn["assistant"]
        )
        for turn in history
    ]

    return ChatHistoryResponse(
        session_id=session_id,
        history=conversation,
        total_turns=len(conversation)
    )