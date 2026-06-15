"""Document API schemas."""

from __future__ import annotations

from pydantic import BaseModel


class DocumentItem(BaseModel):
    filename: str
    display_name: str
    file_type: str = ""
    status: str = ""
    total_chunks: int = 0
    leaf_chunks: int = 0
    visibility: str = "private"
    session_id: str = ""
    updated_at: str = ""


class DocumentListResponse(BaseModel):
    documents: list[DocumentItem]


class DocumentUploadResponse(BaseModel):
    filename: str
    original_filename: str
    total_chunks: int
    parent_chunks: int
    leaf_chunks: int
    status: str
    visibility: str
    session_id: str


class DocumentDeleteResponse(BaseModel):
    filename: str
    display_name: str
    removed_chunks: int
