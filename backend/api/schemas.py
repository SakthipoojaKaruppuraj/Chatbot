
from pydantic import BaseModel, Field
from typing import Optional, List


class ChatRequest(BaseModel):
    """
    Schema for incoming chatbot messages.
    """

    message: str = Field(
        ...,
        min_length=1,
        description="User's message"
    )

    session_id: str = Field(
        ...,
        min_length=1,
        description="Unique conversation session ID"
    )


class ChatResponse(BaseModel):
    """
    Schema for chatbot responses.
    """

    session_id: str

    user_message: str

    bot_response: str

    intent: str

    rewritten_query: str


class ClearMemoryRequest(BaseModel):
    """
    Schema for clearing a conversation.
    """

    session_id: str = Field(
        ...,
        min_length=1,
        description="Unique conversation session ID"
    )


class ClearMemoryResponse(BaseModel):
    """
    Schema for memory clearing response.
    """

    session_id: str

    message: str


class HealthResponse(BaseModel):
    """
    Schema for API health status.
    """

    status: str

    message: str
    
class ConversationTurn(BaseModel):
    user: str
    assistant: str


class ChatHistoryResponse(BaseModel):
    session_id: str
    history: List[ConversationTurn]
    total_turns: int
