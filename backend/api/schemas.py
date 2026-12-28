
from datetime import datetime
from typing import Optional, List

from pydantic import (
    BaseModel,
    Field,
    EmailStr,
    field_validator,
)


class ChatRequest(BaseModel):
    message: str = Field(
        ...,
        strict=True,
        min_length=1,
        max_length=2000
    )
    session_id: str = Field(
        ...,
        strict=True,
        min_length=1,
        max_length=128,
        pattern=r"^[A-Za-z0-9_-]+$"
    )
    owner_id: Optional[str] = Field(
        default=None,
        strict=True,
        min_length=1,
        max_length=64,
        pattern=r"^[A-Za-z0-9_-]+$"
    )

    @field_validator("message", "session_id")
    @classmethod
    def reject_whitespace_only(cls, value):
        if not value.strip():
            raise ValueError("Field cannot contain only whitespace.")
        return value

    @field_validator("owner_id")
    @classmethod
    def reject_whitespace_owner_id(cls, value):
        if value is not None and not value.strip():
            raise ValueError("owner_id cannot contain only whitespace.")
        return value


class ChatResponse(BaseModel):
    session_id: str
    user_message: str
    bot_response: str
    intent: str
    rewritten_query: str
    cache: Optional[dict] = None


class ClearMemoryRequest(BaseModel):
    session_id: str = Field(
        ...,
        strict=True,
        min_length=1,
        max_length=128,
        pattern=r"^[A-Za-z0-9_-]+$"
    )
    owner_id: Optional[str] = Field(
        default=None,
        strict=True,
        min_length=1,
        max_length=64,
        pattern=r"^[A-Za-z0-9_-]+$"
    )

    @field_validator("session_id")
    @classmethod
    def reject_whitespace_only(cls, value):
        if not value.strip():
            raise ValueError("Session ID cannot contain only whitespace.")
        return value

    @field_validator("owner_id")
    @classmethod
    def reject_whitespace_owner_id(cls, value):
        if value is not None and not value.strip():
            raise ValueError("owner_id cannot contain only whitespace.")
        return value


class ClearMemoryResponse(BaseModel):
    session_id: str
    message: str


class ClearAllHistoryResponse(BaseModel):
    deleted_conversations: int
    message: str


class HealthResponse(BaseModel):
    status: str
    message: str
    details: Optional[dict] = None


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
    email: EmailStr = Field(
        ...,
        min_length=5,
        max_length=255
    )
    password: str = Field(
        ...,
        strict=True,
        min_length=8,
        max_length=128
    )

    @field_validator("password")
    @classmethod
    def reject_whitespace_password(cls, value):
        if not value.strip():
            raise ValueError("Password cannot contain only whitespace.")
        return value


class LoginRequest(BaseModel):
    email: EmailStr = Field(
        ...,
        min_length=5,
        max_length=255
    )
    password: str = Field(
        ...,
        strict=True,
        min_length=1,
        max_length=128
    )

    @field_validator("password")
    @classmethod
    def reject_whitespace_password(cls, value):
        if not value.strip():
            raise ValueError("Password cannot contain only whitespace.")
        return value


class AuthResponse(BaseModel):
    user_id: int
    email: str
    access_token: str
    token_type: str = "bearer"
