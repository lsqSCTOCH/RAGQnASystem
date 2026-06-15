"""Full system health checks for the FastAPI backend."""

from __future__ import annotations

import socket
from dataclasses import asdict, dataclass
from urllib import request
from urllib.parse import urlparse

import py2neo
from sqlalchemy import text

from config import settings
from db.database import SessionLocal, init_db
from rag.milvus_store import MilvusDocumentStore, MilvusSettings


@dataclass
class ServiceHealth:
    name: str
    status: str
    detail: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def _ok(name: str, detail: str = "") -> ServiceHealth:
    return ServiceHealth(name=name, status="ok", detail=detail)


def _warn(name: str, detail: str = "") -> ServiceHealth:
    return ServiceHealth(name=name, status="warning", detail=detail)


def _fail(name: str, exc: Exception | str) -> ServiceHealth:
    return ServiceHealth(name=name, status="error", detail=str(exc))


def _safe_url(url: str) -> str:
    parsed = urlparse(url)
    if not parsed.scheme:
        return url
    host = parsed.hostname or ""
    port = f":{parsed.port}" if parsed.port else ""
    path = parsed.path or ""
    return f"{parsed.scheme}://{host}{port}{path}"


def check_postgres() -> ServiceHealth:
    try:
        init_db()
        db = SessionLocal()
        try:
            db.execute(text("SELECT 1"))
        finally:
            db.close()
        return _ok("postgres", _safe_url(settings.POSTGRES_URL))
    except Exception as exc:
        return _fail("postgres", exc)


def check_neo4j() -> ServiceHealth:
    try:
        graph = py2neo.Graph(
            settings.NEO4J_URL,
            user=settings.NEO4J_USER,
            password=settings.NEO4J_PASSWORD,
            name=settings.NEO4J_DBNAME,
        )
        graph.run("RETURN 1").data()
        return _ok("neo4j", settings.NEO4J_URL)
    except Exception as exc:
        return _fail("neo4j", exc)


def check_milvus() -> ServiceHealth:
    try:
        cfg = MilvusSettings(
            host=settings.MILVUS_HOST,
            port=settings.MILVUS_PORT,
            collection_name=settings.MILVUS_COLLECTION,
            uri=f"http://{settings.MILVUS_HOST}:{settings.MILVUS_PORT}",
            timeout=min(settings.MILVUS_TIMEOUT, 3.0),
            dense_dim=settings.DENSE_EMBEDDING_DIM,
        )
        store = MilvusDocumentStore(cfg)
        store.init_collection()
        if not store.has_collection():
            return _fail("milvus", "collection does not exist")
        return _ok("milvus", f"{settings.MILVUS_HOST}:{settings.MILVUS_PORT}/{settings.MILVUS_COLLECTION}")
    except Exception as exc:
        return _fail("milvus", exc)


def check_redis() -> ServiceHealth:
    try:
        parsed = urlparse(settings.REDIS_URL)
        host = parsed.hostname or "localhost"
        port = parsed.port or 6379
        with socket.create_connection((host, port), timeout=2):
            pass
        return _ok("redis", _safe_url(settings.REDIS_URL))
    except Exception as exc:
        return _fail("redis", exc)


def check_ollama() -> ServiceHealth:
    try:
        req = request.Request("http://127.0.0.1:11434/api/tags", method="GET")
        with request.urlopen(req, timeout=2) as response:
            if response.status >= 400:
                return _fail("ollama", f"HTTP {response.status}")
        return _ok("ollama", f"fallback model={settings.OLLAMA_FALLBACK_MODEL}")
    except Exception as exc:
        return _fail("ollama", exc)


def check_cloud_llm_config() -> ServiceHealth:
    if settings.CLOUD_LLM_BASE_URL and settings.CLOUD_LLM_API_KEY and settings.CLOUD_LLM_MODEL:
        return _ok("cloud_llm", f"{settings.CLOUD_LLM_BASE_URL} model={settings.CLOUD_LLM_MODEL}")
    return _warn("cloud_llm", "not configured; Ollama fallback will be used")


def full_health_check() -> dict:
    services = [
        _ok("api", "FastAPI service is running"),
        check_postgres(),
        check_neo4j(),
        check_milvus(),
        check_redis(),
        check_ollama(),
        check_cloud_llm_config(),
    ]
    overall = "ok"
    if any(item.status == "error" for item in services):
        overall = "degraded"
    elif any(item.status == "warning" for item in services):
        overall = "warning"
    return {
        "status": overall,
        "services": [item.to_dict() for item in services],
    }
