"""Chat request and response models."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1)
    session_id: str | None = None
    include_debug: bool = False


class ChatResponse(BaseModel):
    answer: str
    session_id: str
    references: list[dict[str, Any]] = Field(default_factory=list)
    route: dict[str, Any] = Field(default_factory=dict)
    debug: dict[str, Any] = Field(default_factory=dict)


class ChatSessionItem(BaseModel):
    session_id: str
    title: str
    updated_at: str
    message_count: int = 0


class ChatSessionListResponse(BaseModel):
    sessions: list[ChatSessionItem]


class ChatSessionCreateRequest(BaseModel):
    title: str = "新对话"


class ChatSessionCreateResponse(BaseModel):
    session_id: str
    title: str


class ChatSessionDeleteResponse(BaseModel):
    session_id: str
    deleted: bool = True


class ChatMessageItem(BaseModel):
    role: str
    content: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    references: list[dict[str, Any]] = Field(default_factory=list)
    route: dict[str, Any] = Field(default_factory=dict)
    debug: dict[str, Any] = Field(default_factory=dict)


class ChatSessionMessagesResponse(BaseModel):
    session_id: str
    messages: list[ChatMessageItem]
