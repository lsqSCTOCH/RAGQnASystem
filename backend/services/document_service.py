"""Document management service for FastAPI endpoints."""

from __future__ import annotations

from pathlib import Path
from fastapi import UploadFile

from backend.services.auth_service import AuthenticatedUser
from document_admin import (
    delete_indexed_document,
    index_uploaded_document,
    list_indexed_documents,
    save_uploaded_document,
)


def _normalize_document_row(row: dict) -> dict:
    return {
        "filename": row.get("内部文件名", ""),
        "display_name": row.get("文件名", ""),
        "file_type": row.get("类型", ""),
        "status": row.get("状态", ""),
        "total_chunks": int(row.get("总分块", 0) or 0),
        "leaf_chunks": int(row.get("可检索分块", 0) or 0),
        "visibility": row.get("可见性", "private"),
        "session_id": row.get("对话ID", ""),
        "updated_at": row.get("更新时间", ""),
    }


def list_my_documents(user: AuthenticatedUser, session_id: str) -> list[dict]:
    if not session_id:
        raise ValueError("缺少对话 ID")
    rows = list_indexed_documents(username=user.username, visibility="private", session_id=session_id)
    return [_normalize_document_row(row) for row in rows]


def upload_my_document(user: AuthenticatedUser, uploaded_file: UploadFile, session_id: str) -> dict:
    """Save and index one private user document."""
    if not session_id:
        raise ValueError("请先选择或创建一个对话，再上传文档")
    if not uploaded_file.filename:
        raise ValueError("上传文件缺少文件名")

    saved_path = save_uploaded_document(
        uploaded_file.file,
        uploaded_file.filename,
        username=user.username,
        visibility="private",
        session_id=session_id,
    )
    result = index_uploaded_document(
        Path(saved_path),
        user.username,
        visibility="private",
        original_filename=uploaded_file.filename,
        session_id=session_id,
    )
    return {
        "filename": result["filename"],
        "original_filename": result["original_filename"],
        "total_chunks": result["total_chunks"],
        "parent_chunks": result["parent_chunks"],
        "leaf_chunks": result["leaf_chunks"],
        "status": result["status"],
        "visibility": result["visibility"],
        "session_id": result["session_id"],
    }


def delete_my_document(user: AuthenticatedUser, filename: str, session_id: str) -> dict:
    if not session_id:
        raise ValueError("缺少对话 ID")
    return delete_indexed_document(filename, username=user.username, session_id=session_id)
