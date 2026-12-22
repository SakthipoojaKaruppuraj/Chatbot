
from datetime import datetime
from typing import Optional, List

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1)
    session_id: str = Field(..., min_length=1)
    owner_id: Optional[str] = None


class ChatResponse(BaseModel):
    session_id: str
    user_message: str
    bot_response: str
    intent: str
    rewritten_query: str
    cache: Optional[dict] = None


class ClearMemoryRequest(BaseModel):
    session_id: str = Field(..., min_length=1)
    owner_id: Optional[str] = None


class ClearMemoryResponse(BaseModel):
    session_id: str
    message: str


class HealthResponse(BaseModel):
    status: str
    message: str


class ConversationTurn(BaseModel):
    user: str
    assistant: str
    products: List[dict] = Field(default_factory=list)


class ChatHistoryResponse(BaseModel):
    session_id: str
    history: List[ConversationTurn]
    total_turns: int


class ConversationItem(BaseModel):
    session_id: str
    title: str
    created_at: datetime
    updated_at: datetime


class ConversationListResponse(BaseModel):
    conversations: List[ConversationItem]
    total_conversations: int
    

class RegisterRequest(BaseModel):
    email: str = Field(..., min_length=5, max_length=255)
    password: str = Field(..., min_length=8, max_length=128)


class LoginRequest(BaseModel):
    email: str = Field(..., min_length=5, max_length=255)
    password: str = Field(..., min_length=1, max_length=128)


class AuthResponse(BaseModel):
    user_id: int
    email: str
    access_token: str
    token_type: str = "bearer"

