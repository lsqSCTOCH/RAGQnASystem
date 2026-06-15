"""文档 RAG 检索入口。"""

from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import dataclass

from db.database import SessionLocal
from db.models import DocumentChunk
from rag.embedding import EmbeddingService, embedding_service
from rag.milvus_store import MilvusDocumentStore, get_milvus_document_store

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class AutoMergeConfig:
    """Auto-merging 阈值配置。

    min_l3_for_l2: 同一个 L2 父块下命中的 L3 数量达到该值时，用 L2 替换这些 L3。
    min_l2_for_l1: 同一个 L1 父块下聚合出的 L2 数量达到该值时，用 L1 替换这些 L2。
    """

    enabled: bool = True
    min_l3_for_l2: int = 2
    min_l2_for_l1: int = 2


class DocumentRetriever:
    """基于 Milvus 的 dense+sparse 文档检索。"""

    def __init__(
        self,
        embedder: EmbeddingService | None = None,
        store: MilvusDocumentStore | None = None,
        auto_merge_config: AutoMergeConfig | None = None,
    ) -> None:
        self.embedder = embedder or embedding_service
        self.store = store or get_milvus_document_store()
        self.auto_merge_config = auto_merge_config or AutoMergeConfig()

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        filter_expr: str = "",
        *,
        auto_merge: bool | None = None,
    ) -> list[dict]:
        dense_embeddings, sparse_embeddings = self.embedder.get_all_embeddings([query])
        dense = dense_embeddings[0]
        sparse = sparse_embeddings[0]
        try:
            results = self.store.hybrid_retrieve(
                dense_embedding=dense,
                sparse_embedding=sparse,
                top_k=max(top_k * 3, top_k),
                filter_expr=filter_expr,
            )
        except Exception:
            logger.exception("Hybrid retrieve failed, falling back to dense retrieve")
            results = self.store.dense_retrieve(
                dense_embedding=dense,
                top_k=max(top_k * 3, top_k),
                filter_expr=filter_expr,
            )
        should_merge = self.auto_merge_config.enabled if auto_merge is None else auto_merge
        if should_merge:
            results = self._auto_merge(results)
        return results[:top_k]

    def _auto_merge(self, results: list[dict]) -> list[dict]:
        """根据 L3 命中情况，把结果提升到更自然的父级上下文。"""
        if not results:
            return []

        by_parent_l2: dict[str, list[dict]] = defaultdict(list)
        passthrough: list[dict] = []
        for item in results:
            if int(item.get("chunk_level", 0) or 0) == 3 and item.get("parent_chunk_id"):
                by_parent_l2[item["parent_chunk_id"]].append(item)
            else:
                passthrough.append(item)

        merged: list[dict] = []
        l2_parent_groups: dict[str, list[dict]] = defaultdict(list)
        for parent_id, children in by_parent_l2.items():
            children = sorted(children, key=lambda x: float(x.get("score", 0) or 0), reverse=True)
            if len(children) >= self.auto_merge_config.min_l3_for_l2:
                parent = self._load_chunk(parent_id)
                if parent:
                    parent_item = self._build_parent_result(parent, children, merge_level="L2")
                    merged.append(parent_item)
                    if parent_item.get("parent_chunk_id"):
                        l2_parent_groups[parent_item["parent_chunk_id"]].append(parent_item)
                    continue
            merged.extend(children)

        final_results: list[dict] = []
        promoted_l2_ids: set[str] = set()
        for root_id, l2_items in l2_parent_groups.items():
            if len(l2_items) < self.auto_merge_config.min_l2_for_l1:
                continue
            root = self._load_chunk(root_id)
            if not root:
                continue
            root_item = self._build_parent_result(root, l2_items, merge_level="L1")
            final_results.append(root_item)
            promoted_l2_ids.update(item.get("chunk_id", "") for item in l2_items)

        final_results.extend(
            item for item in merged + passthrough
            if item.get("chunk_id", "") not in promoted_l2_ids
        )
        return self._dedupe_and_sort(final_results)

    @staticmethod
    def _load_chunk(chunk_id: str) -> DocumentChunk | None:
        db = SessionLocal()
        try:
            return db.query(DocumentChunk).filter(DocumentChunk.chunk_id == chunk_id).first()
        finally:
            db.close()

    @staticmethod
    def _build_parent_result(parent: DocumentChunk, children: list[dict], merge_level: str) -> dict:
        best_score = max(float(item.get("score", 0) or 0) for item in children)
        child_ids = [item.get("chunk_id", "") for item in children if item.get("chunk_id")]
        first_child = children[0] if children else {}
        return {
            "id": parent.id,
            "text": parent.text,
            "filename": parent.filename,
            "file_type": parent.file_type,
            "file_path": parent.file_path,
            "page_number": parent.page_number,
            "chunk_id": parent.chunk_id,
            "parent_chunk_id": parent.parent_chunk_id,
            "root_chunk_id": parent.root_chunk_id,
            "chunk_level": parent.chunk_level,
            "chunk_idx": parent.chunk_idx,
            "score": best_score,
            "auto_merged": True,
            "merge_level": merge_level,
            "merged_from": child_ids,
            "visibility": first_child.get("visibility", "public"),
            "owner_username": first_child.get("owner_username", ""),
            "original_filename": first_child.get("original_filename", ""),
            "session_id": first_child.get("session_id", ""),
        }

    @staticmethod
    def _dedupe_and_sort(results: list[dict]) -> list[dict]:
        seen: set[str] = set()
        unique: list[dict] = []
        for item in sorted(
            results,
            key=lambda x: (
                float(x.get("score", 0) or 0),
                int(x.get("chunk_level", 0) or 0),
            ),
            reverse=True,
        ):
            chunk_id = item.get("chunk_id", "")
            if chunk_id and chunk_id in seen:
                continue
            if chunk_id:
                seen.add(chunk_id)
            unique.append(item)
        return unique
