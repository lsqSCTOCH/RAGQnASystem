"""文档索引入库流程。"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from db.database import SessionLocal, init_db
from db.models import Document, DocumentChunk, User
from rag.document_loader import DocumentLoader
from rag.embedding import EmbeddingService, embedding_service
from rag.milvus_store import MilvusDocumentStore, get_milvus_document_store


class DocumentIndexer:
    """文档索引器：解析/切块 -> PostgreSQL -> Milvus。"""

    def __init__(
        self,
        loader: DocumentLoader | None = None,
        embedder: EmbeddingService | None = None,
        store: MilvusDocumentStore | None = None,
    ) -> None:
        self.loader = loader or DocumentLoader()
        self.embedder = embedder or embedding_service
        self.store = store or get_milvus_document_store()

    def _remove_existing_document(self, filename: str) -> None:
        db = SessionLocal()
        try:
            old_chunks = db.query(DocumentChunk).filter(DocumentChunk.filename == filename).all()
            old_texts = [chunk.text for chunk in old_chunks]
            if old_texts:
                self.embedder.increment_remove_documents(old_texts)
            db.query(Document).filter(Document.filename == filename).delete(synchronize_session=False)
            db.commit()
        finally:
            db.close()

        self.store.init_collection()
        try:
            self.store.delete(f'filename == "{filename}"')
        except Exception:
            # 删除旧向量失败不阻断新入库；可能是首次入库或 collection 为空。
            pass

    def index_file(
        self,
        file_path: str,
        filename: str | None = None,
        *,
        visibility: str = "public",
        owner_username: str = "",
        original_filename: str = "",
        session_id: str = "",
    ) -> dict:
        """索引单个文件，返回入库统计。"""
        init_db()
        filename = filename or Path(file_path).name
        visibility = visibility if visibility in {"public", "private"} else "public"
        self._remove_existing_document(filename)

        chunks = self.loader.load_document(file_path, filename)
        if not chunks:
            raise ValueError("文档未解析出可用内容")

        parent_chunks = [chunk for chunk in chunks if int(chunk.get("chunk_level", 0) or 0) in (1, 2)]
        leaf_chunks = [chunk for chunk in chunks if int(chunk.get("chunk_level", 0) or 0) == 3]
        if not leaf_chunks:
            raise ValueError("文档未生成可检索的 L3 叶子分块")

        db = SessionLocal()
        try:
            owner_user_id = None
            if owner_username:
                owner = db.query(User).filter(User.username == owner_username).first()
                owner_user_id = owner.id if owner else None
            document = Document(
                filename=filename,
                file_type=leaf_chunks[0].get("file_type", ""),
                file_path=file_path,
                uploaded_by=owner_user_id,
                status="indexing",
                metadata_json={
                    "total_chunks": len(chunks),
                    "parent_chunks": len(parent_chunks),
                    "leaf_chunks": len(leaf_chunks),
                    "visibility": visibility,
                    "owner_username": owner_username,
                    "original_filename": original_filename or Path(file_path).name,
                    "session_id": session_id,
                },
            )
            db.add(document)
            db.flush()

            for chunk in chunks:
                db.add(DocumentChunk(
                    document_id=document.id,
                    chunk_id=chunk.get("chunk_id", ""),
                    text=chunk.get("text", ""),
                    filename=chunk.get("filename", filename),
                    file_type=chunk.get("file_type", ""),
                    file_path=chunk.get("file_path", file_path),
                    page_number=int(chunk.get("page_number", 0) or 0),
                    parent_chunk_id=chunk.get("parent_chunk_id", ""),
                    root_chunk_id=chunk.get("root_chunk_id", ""),
                    chunk_level=int(chunk.get("chunk_level", 0) or 0),
                    chunk_idx=int(chunk.get("chunk_idx", 0) or 0),
                ))

            db.commit()
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()

        texts = [chunk["text"] for chunk in leaf_chunks]
        self.embedder.increment_add_documents(texts)
        dense_embeddings, sparse_embeddings = self.embedder.get_all_embeddings(texts)

        insert_data = [
            {
                "dense_embedding": dense_emb,
                "sparse_embedding": sparse_emb,
                "text": chunk.get("text", ""),
                "filename": chunk.get("filename", filename),
                "file_type": chunk.get("file_type", ""),
                "file_path": chunk.get("file_path", file_path),
                "page_number": int(chunk.get("page_number", 0) or 0),
                "chunk_idx": int(chunk.get("chunk_idx", 0) or 0),
                "chunk_id": chunk.get("chunk_id", ""),
                "parent_chunk_id": chunk.get("parent_chunk_id", ""),
                "root_chunk_id": chunk.get("root_chunk_id", ""),
                "chunk_level": int(chunk.get("chunk_level", 0) or 0),
                "visibility": visibility,
                "owner_username": owner_username,
                "original_filename": original_filename or Path(file_path).name,
                "session_id": session_id,
            }
            for chunk, dense_emb, sparse_emb in zip(leaf_chunks, dense_embeddings, sparse_embeddings)
        ]

        self.store.init_collection()
        self.store.insert(insert_data)

        db = SessionLocal()
        try:
            document = db.query(Document).filter(Document.filename == filename).first()
            if document:
                document.status = "completed"
                document.updated_at = datetime.utcnow()
                db.commit()
        finally:
            db.close()

        return {
            "filename": filename,
            "total_chunks": len(chunks),
            "parent_chunks": len(parent_chunks),
            "leaf_chunks": len(leaf_chunks),
            "status": "completed",
            "visibility": visibility,
            "owner_username": owner_username,
            "original_filename": original_filename or Path(file_path).name,
            "session_id": session_id,
        }
