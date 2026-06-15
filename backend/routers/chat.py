"""Chat endpoints."""

from __future__ import annotations

import json

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse

from backend.routers.auth import get_current_user
from backend.schemas.chat import (
    ChatMessageItem,
    ChatRequest,
    ChatResponse,
    ChatSessionCreateRequest,
    ChatSessionCreateResponse,
    ChatSessionDeleteResponse,
    ChatSessionItem,
    ChatSessionListResponse,
    ChatSessionMessagesResponse,
)
from backend.services.auth_service import AuthenticatedUser
from backend.services.qa_service import answer_chat, stream_answer_chat
from chat_storage import chat_storage


router = APIRouter(tags=["chat"])


def _message_to_api(message: dict) -> ChatMessageItem:
    metadata = {
        key: value
        for key, value in message.items()
        if key not in {
            "role",
            "content",
            "doc_references",
            "query_route",
            "rag_trace",
            "doc_prompt",
            "prompt",
            "yitu",
            "ent",
            "agent_trace",
            "tool_calls",
            "tool_outputs",
            "memory",
        }
    }
    debug = {
        "intents": message.get("yitu", ""),
        "entities": message.get("ent", ""),
        "kg_knowledge": message.get("prompt", ""),
        "doc_knowledge": message.get("doc_prompt", ""),
        "rag_trace": message.get("rag_trace", {}),
        "query_route": message.get("query_route", {}),
        "agent_trace": message.get("agent_trace", {}),
        "tool_calls": message.get("tool_calls", []),
        "tool_outputs": message.get("tool_outputs", []),
        "memory": message.get("memory", {}),
    }
    return ChatMessageItem(
        role=message.get("role", ""),
        content=message.get("content", ""),
        metadata=metadata,
        references=message.get("doc_references", []),
        route=message.get("query_route", {}),
        debug=debug,
    )


@router.get("/sessions", response_model=ChatSessionListResponse)
def list_sessions(
    current_user: AuthenticatedUser = Depends(get_current_user),
) -> ChatSessionListResponse:
    sessions = chat_storage.list_sessions(current_user.username, is_admin=current_user.is_admin)
    return ChatSessionListResponse(
        sessions=[ChatSessionItem(**item) for item in sessions]
    )


@router.post("/sessions", response_model=ChatSessionCreateResponse)
def create_session(
    payload: ChatSessionCreateRequest,
    current_user: AuthenticatedUser = Depends(get_current_user),
) -> ChatSessionCreateResponse:
    title = payload.title.strip() or "新对话"
    session_id = chat_storage.create_session(
        current_user.username,
        is_admin=current_user.is_admin,
        title=title,
    )
    return ChatSessionCreateResponse(session_id=session_id, title=title)


@router.get("/sessions/{session_id}", response_model=ChatSessionMessagesResponse)
def get_session_messages(
    session_id: str,
    current_user: AuthenticatedUser = Depends(get_current_user),
) -> ChatSessionMessagesResponse:
    messages = chat_storage.load_messages(
        current_user.username,
        session_id,
        is_admin=current_user.is_admin,
    )
    return ChatSessionMessagesResponse(
        session_id=session_id,
        messages=[_message_to_api(message) for message in messages],
    )


@router.delete("/sessions/{session_id}", response_model=ChatSessionDeleteResponse)
def delete_session(
    session_id: str,
    current_user: AuthenticatedUser = Depends(get_current_user),
) -> ChatSessionDeleteResponse:
    deleted = chat_storage.delete_session(
        current_user.username,
        session_id,
        is_admin=current_user.is_admin,
    )
    if not deleted:
        raise HTTPException(status_code=404, detail="会话不存在，或你没有权限删除它")
    return ChatSessionDeleteResponse(session_id=session_id)


@router.post("", response_model=ChatResponse)
def chat(
    payload: ChatRequest,
    current_user: AuthenticatedUser = Depends(get_current_user),
) -> ChatResponse:
    try:
        result = answer_chat(
            user=current_user,
            message=payload.message.strip(),
            session_id=payload.session_id,
            include_debug=payload.include_debug,
        )
        return ChatResponse(**result)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"问答处理失败：{exc}") from exc


def _sse_event(payload: dict) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


@router.post("/stream")
def chat_stream(
    payload: ChatRequest,
    current_user: AuthenticatedUser = Depends(get_current_user),
) -> StreamingResponse:
    def event_generator():
        try:
            for event in stream_answer_chat(
                user=current_user,
                message=payload.message.strip(),
                session_id=payload.session_id,
                include_debug=payload.include_debug,
            ):
                yield _sse_event(event)
        except Exception as exc:
            yield _sse_event({"type": "error", "message": f"问答处理失败：{exc}"})

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )
