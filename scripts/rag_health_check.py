"""检查文档 RAG 基础设施连接。

用法：

    python scripts/rag_health_check.py
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sqlalchemy import text

from db.database import SessionLocal, init_db
from rag.milvus_store import get_milvus_document_store


def check_postgres() -> None:
    init_db()
    db = SessionLocal()
    try:
        db.execute(text("SELECT 1"))
    finally:
        db.close()
    print("PostgreSQL: OK")


def check_milvus() -> None:
    store = get_milvus_document_store()
    store.init_collection()
    exists = store.has_collection()
    if not exists:
        raise RuntimeError("Milvus collection was not created")
    print(f"Milvus: OK ({store.collection_name})")


def main() -> None:
    check_postgres()
    check_milvus()
    print("RAG infrastructure health check passed.")


if __name__ == "__main__":
    main()
