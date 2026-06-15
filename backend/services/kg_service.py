"""Knowledge graph import service for FastAPI endpoints."""

from __future__ import annotations

from fastapi import UploadFile
import py2neo

from backend.services.auth_service import AuthenticatedUser
from config import settings
from kg_ingestion import (
    create_kg_import_job,
    fail_kg_import_job,
    finish_kg_import_job,
    import_kg_file_to_neo4j,
    list_kg_import_jobs,
    save_uploaded_kg_file,
)


def _normalize_job_row(row: dict) -> dict:
    return {
        "filename": row.get("文件名", ""),
        "imported_by": row.get("导入人", ""),
        "status": row.get("状态", ""),
        "diseases": int(row.get("疾病", 0) or 0),
        "entities": int(row.get("实体", 0) or 0),
        "relationships": int(row.get("关系", 0) or 0),
        "skipped": int(row.get("跳过", 0) or 0),
        "error": row.get("错误", ""),
        "updated_at": row.get("时间", ""),
    }


def list_import_jobs(limit: int = 20) -> list[dict]:
    return [_normalize_job_row(row) for row in list_kg_import_jobs(limit=limit)]


def import_kg_upload(user: AuthenticatedUser, uploaded_file: UploadFile) -> dict:
    """Import an uploaded JSON/JSONL file into Neo4j."""
    if not uploaded_file.filename:
        raise ValueError("上传文件缺少文件名")

    job_id = None
    saved_path = None
    try:
        saved_path = save_uploaded_kg_file(uploaded_file.file, uploaded_file.filename)
        job_id = create_kg_import_job(uploaded_file.filename, saved_path, user.username)
        graph = py2neo.Graph(
            settings.NEO4J_URL,
            user=settings.NEO4J_USER,
            password=settings.NEO4J_PASSWORD,
            name=settings.NEO4J_DBNAME,
        )
        result = import_kg_file_to_neo4j(graph, saved_path)
        finish_kg_import_job(job_id, result)
        return {
            "filename": uploaded_file.filename,
            "diseases": result.diseases,
            "entities": result.entities,
            "relationships": result.relationships,
            "skipped": result.skipped,
            "status": "completed",
        }
    except Exception as exc:
        fail_kg_import_job(job_id, str(exc))
        raise
