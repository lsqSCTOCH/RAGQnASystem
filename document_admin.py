"""Streamlit 文档管理辅助函数。

这里保持轻量：列表查询只依赖 PostgreSQL；真正较重的文档索引与 embedding
模型加载放到上传按钮点击后再执行。
"""

from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path
from typing import BinaryIO

from config import settings
from db.database import SessionLocal, init_db
from db.models import Document, DocumentChunk


ALLOWED_DOCUMENT_SUFFIXES = {
    ".txt",
    ".md",
    ".pdf",
    ".docx",
    ".xlsx",
    ".png",
    ".jpg",
    ".jpeg",
    ".webp",
    ".bmp",
    ".tif",
    ".tiff",
}


def sanitize_filename(filename: str) -> str:
    """保留原文件名含义，同时去掉路径和不适合保存的字符。"""
    name = Path(filename).name.strip()
    stem = Path(name).stem
    suffix = Path(name).suffix.lower()
    safe_stem = re.sub(r"[^0-9A-Za-z\u4e00-\u9fff._-]+", "_", stem).strip("._-")
    if not safe_stem:
        safe_stem = f"document_{datetime.utcnow().strftime('%Y%m%d%H%M%S')}"
    return f"{safe_stem}{suffix}"


def validate_document_filename(filename: str) -> None:
    """检查上传文件类型是否属于当前文档解析器支持范围。"""
    suffix = Path(filename).suffix.lower()
    if suffix not in ALLOWED_DOCUMENT_SUFFIXES:
        allowed = "、".join(sorted(ALLOWED_DOCUMENT_SUFFIXES))
        raise ValueError(f"暂不支持 {suffix or '无扩展名'} 文件，请上传：{allowed}")


def save_uploaded_document(
    uploaded_file: BinaryIO,
    filename: str,
    *,
    username: str = "",
    visibility: str = "public",
    session_id: str = "",
) -> Path:
    """把 Streamlit 上传文件保存到 RAG_UPLOAD_DIR。"""
    validate_document_filename(filename)
    upload_dir = Path(settings.RAG_UPLOAD_DIR)
    upload_dir.mkdir(parents=True, exist_ok=True)
    safe_name = sanitize_filename(filename)
    if visibility == "private" and username:
        owner_prefix = sanitize_filename(username).rsplit(".", 1)[0]
        if session_id:
            session_prefix = sanitize_filename(session_id).rsplit(".", 1)[0]
            safe_name = f"{owner_prefix}__{session_prefix}__{safe_name}"
        else:
            safe_name = f"{owner_prefix}__{safe_name}"
    file_path = upload_dir / safe_name
    with file_path.open("wb") as f:
        f.write(uploaded_file.read())
    return file_path


def index_uploaded_document(
    file_path: Path,
    username: str,
    *,
    visibility: str = "public",
    original_filename: str = "",
    session_id: str = "",
) -> dict:
    """调用文档索引器入库，并记录上传者名称到文档 metadata。"""
    from rag.indexer import DocumentIndexer

    init_db()
    result = DocumentIndexer().index_file(
        str(file_path),
        file_path.name,
        visibility=visibility,
        owner_username=username if visibility == "private" else "",
        original_filename=original_filename or file_path.name,
        session_id=session_id if visibility == "private" else "",
    )

    db = SessionLocal()
    try:
        document = db.query(Document).filter(Document.filename == file_path.name).first()
        if document:
            metadata = dict(document.metadata_json or {})
            metadata["uploaded_by_username"] = username
            metadata["visibility"] = visibility
            metadata["owner_username"] = username if visibility == "private" else ""
            metadata["original_filename"] = original_filename or metadata.get("original_filename") or file_path.name
            metadata["session_id"] = session_id if visibility == "private" else ""
            metadata["source"] = "streamlit_admin_upload" if visibility == "public" else "streamlit_user_upload"
            document.metadata_json = metadata
            document.updated_at = datetime.utcnow()
            db.commit()
    finally:
        db.close()

    result["session_id"] = session_id if visibility == "private" else ""
    return result


def list_indexed_documents(
    *,
    username: str = "",
    visibility: str | None = None,
    session_id: str | None = None,
) -> list[dict]:
    """返回已入库文档及其分块统计，供管理界面展示。"""
    init_db()
    db = SessionLocal()
    try:
        query = db.query(Document)
        if visibility:
            query = query.filter(Document.metadata_json["visibility"].as_string() == visibility)
        if username:
            query = query.filter(Document.metadata_json["owner_username"].as_string() == username)
        if session_id is not None:
            query = query.filter(Document.metadata_json["session_id"].as_string() == session_id)
        documents = query.order_by(Document.updated_at.desc()).all()
        rows = []
        for document in documents:
            total_chunks = (
                db.query(DocumentChunk)
                .filter(DocumentChunk.document_id == document.id)
                .count()
            )
            leaf_chunks = (
                db.query(DocumentChunk)
                .filter(
                    DocumentChunk.document_id == document.id,
                    DocumentChunk.chunk_level == 3,
                )
                .count()
            )
            metadata = document.metadata_json or {}
            rows.append({
                "内部文件名": document.filename,
                "文件名": metadata.get("original_filename") or document.filename,
                "类型": document.file_type,
                "状态": document.status,
                "总分块": total_chunks,
                "可检索分块": leaf_chunks,
                "上传者": metadata.get("uploaded_by_username", ""),
                "可见性": metadata.get("visibility", "public"),
                "对话ID": metadata.get("session_id", ""),
                "更新时间": document.updated_at.strftime("%Y-%m-%d %H:%M:%S"),
            })
        return rows
    finally:
        db.close()


def delete_indexed_document(filename: str, *, username: str = "", session_id: str = "") -> dict:
    """删除一个已索引文档：PostgreSQL 记录、Milvus 向量、本地文件和 BM25 统计。"""
    init_db()
    db = SessionLocal()
    removed_texts: list[str] = []
    file_path = ""
    display_name = filename
    try:
        query = db.query(Document).filter(Document.filename == filename)
        if username:
            query = query.filter(Document.metadata_json["owner_username"].as_string() == username)
        if session_id:
            query = query.filter(Document.metadata_json["session_id"].as_string() == session_id)
        document = query.first()
        if not document:
            raise ValueError("没有找到这个文档，或你没有权限删除它")

        metadata = document.metadata_json or {}
        display_name = metadata.get("original_filename") or document.filename
        file_path = document.file_path
        removed_texts = [
            row[0]
            for row in db.query(DocumentChunk.text)
            .filter(
                DocumentChunk.document_id == document.id,
                DocumentChunk.chunk_level == 3,
            )
            .all()
        ]
        db.delete(document)
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()

    from rag.embedding import embedding_service
    from rag.milvus_store import get_milvus_document_store

    if removed_texts:
        embedding_service.increment_remove_documents(removed_texts)

    store = get_milvus_document_store()
    store.init_collection()
    try:
        store.delete(f'filename == "{filename}"')
    except Exception:
        pass

    if file_path:
        path = Path(file_path)
        try:
            if path.is_file():
                path.unlink()
        except OSError:
            pass

    return {
        "filename": filename,
        "display_name": display_name,
        "removed_chunks": len(removed_texts),
    }
