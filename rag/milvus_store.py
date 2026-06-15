"""Milvus 文档向量库访问层。"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Callable, Iterator, TypeVar

from pymilvus import AnnSearchRequest, DataType, MilvusClient, RRFRanker

from config import settings


T = TypeVar("T")


@dataclass(frozen=True)
class MilvusSettings:
    host: str
    port: str
    collection_name: str
    uri: str
    timeout: float
    dense_dim: int

    @classmethod
    def from_app_settings(cls) -> "MilvusSettings":
        return cls(
            host=settings.MILVUS_HOST,
            port=settings.MILVUS_PORT,
            collection_name=settings.MILVUS_COLLECTION,
            uri=f"http://{settings.MILVUS_HOST}:{settings.MILVUS_PORT}",
            timeout=settings.MILVUS_TIMEOUT,
            dense_dim=settings.DENSE_EMBEDDING_DIM,
        )


@contextmanager
def milvus_client_session(cfg: MilvusSettings | None = None) -> Iterator[MilvusClient]:
    """短生命周期 Milvus 客户端会话。"""
    settings_ = cfg or MilvusSettings.from_app_settings()
    client = MilvusClient(uri=settings_.uri, timeout=settings_.timeout)
    try:
        yield client
    finally:
        client.close()


class MilvusDocumentStore:
    """文档 RAG 使用的 Milvus collection 读写封装。"""

    def __init__(self, cfg: MilvusSettings | None = None) -> None:
        self.cfg = cfg or MilvusSettings.from_app_settings()

    @property
    def collection_name(self) -> str:
        return self.cfg.collection_name

    def _run(self, operation: Callable[[MilvusClient], T]) -> T:
        with milvus_client_session(self.cfg) as client:
            return operation(client)

    @staticmethod
    def ensure_collection(client: MilvusClient, collection_name: str, dense_dim: int) -> None:
        """创建 Milvus collection；已存在时直接返回。"""
        if client.has_collection(collection_name):
            return

        schema = client.create_schema(auto_id=True, enable_dynamic_field=True)
        schema.add_field("id", DataType.INT64, is_primary=True, auto_id=True)
        schema.add_field("dense_embedding", DataType.FLOAT_VECTOR, dim=dense_dim)
        schema.add_field("sparse_embedding", DataType.SPARSE_FLOAT_VECTOR)
        schema.add_field("text", DataType.VARCHAR, max_length=4000)
        schema.add_field("filename", DataType.VARCHAR, max_length=255)
        schema.add_field("file_type", DataType.VARCHAR, max_length=50)
        schema.add_field("file_path", DataType.VARCHAR, max_length=1024)
        schema.add_field("page_number", DataType.INT64)
        schema.add_field("chunk_idx", DataType.INT64)
        schema.add_field("chunk_id", DataType.VARCHAR, max_length=512)
        schema.add_field("parent_chunk_id", DataType.VARCHAR, max_length=512)
        schema.add_field("root_chunk_id", DataType.VARCHAR, max_length=512)
        schema.add_field("chunk_level", DataType.INT64)

        index_params = client.prepare_index_params()
        index_params.add_index(
            field_name="dense_embedding",
            index_type="HNSW",
            metric_type="IP",
            params={"M": 16, "efConstruction": 256},
        )
        index_params.add_index(
            field_name="sparse_embedding",
            index_type="SPARSE_INVERTED_INDEX",
            metric_type="IP",
            params={"drop_ratio_build": 0.2},
        )
        client.create_collection(
            collection_name=collection_name,
            schema=schema,
            index_params=index_params,
        )

    def init_collection(self) -> None:
        """确保 collection 存在。"""
        self._run(
            lambda client: self.ensure_collection(
                client,
                self.collection_name,
                self.cfg.dense_dim,
            )
        )

    def has_collection(self) -> bool:
        return self._run(lambda client: client.has_collection(self.collection_name))

    def query(self, filter_expr: str = "", output_fields: list[str] | None = None, limit: int = 1000):
        fields = output_fields or ["filename", "file_type", "chunk_id"]
        expr = filter_expr.strip() if filter_expr.strip() else "id >= 0"
        return self._run(
            lambda client: client.query(
                collection_name=self.collection_name,
                filter=expr,
                output_fields=fields,
                limit=limit,
            )
        )

    def insert(self, data: list[dict]):
        return self._run(lambda client: client.insert(self.collection_name, data))

    def get_chunks_by_ids(self, chunk_ids: list[str]) -> list[dict]:
        ids = [item for item in chunk_ids if item]
        if not ids:
            return []
        quoted_ids = ", ".join(f'"{item}"' for item in ids)
        return self.query(
            filter_expr=f"chunk_id in [{quoted_ids}]",
            output_fields=[
                "text",
                "filename",
                "file_type",
                "page_number",
                "chunk_id",
                "parent_chunk_id",
                "root_chunk_id",
                "chunk_level",
                "chunk_idx",
                "visibility",
                "owner_username",
                "original_filename",
                "session_id",
            ],
            limit=len(ids),
        )

    def dense_retrieve(
        self,
        dense_embedding: list[float],
        top_k: int = 5,
        filter_expr: str = "",
    ) -> list[dict]:
        def _search(client: MilvusClient):
            return client.search(
                collection_name=self.collection_name,
                data=[dense_embedding],
                anns_field="dense_embedding",
                search_params={"metric_type": "IP", "params": {"ef": 64}},
                limit=top_k,
                output_fields=[
                    "text",
                    "filename",
                    "file_type",
                    "page_number",
                    "chunk_id",
                    "parent_chunk_id",
                    "root_chunk_id",
                    "chunk_level",
                    "chunk_idx",
                    "visibility",
                    "owner_username",
                    "original_filename",
                    "session_id",
                ],
                filter=filter_expr,
            )

        return _format_search_results(self._run(_search))

    def hybrid_retrieve(
        self,
        dense_embedding: list[float],
        sparse_embedding: dict[int, float],
        top_k: int = 5,
        rrf_k: int = 60,
        filter_expr: str = "",
    ) -> list[dict]:
        output_fields = [
            "text",
            "filename",
            "file_type",
            "page_number",
            "chunk_id",
            "parent_chunk_id",
            "root_chunk_id",
            "chunk_level",
            "chunk_idx",
            "visibility",
            "owner_username",
            "original_filename",
            "session_id",
        ]
        dense_search = AnnSearchRequest(
            data=[dense_embedding],
            anns_field="dense_embedding",
            param={"metric_type": "IP", "params": {"ef": 64}},
            limit=top_k * 2,
            expr=filter_expr,
        )
        sparse_search = AnnSearchRequest(
            data=[sparse_embedding],
            anns_field="sparse_embedding",
            param={"metric_type": "IP", "params": {"drop_ratio_search": 0.2}},
            limit=top_k * 2,
            expr=filter_expr,
        )
        reranker = RRFRanker(k=rrf_k)

        def _search(client: MilvusClient):
            return client.hybrid_search(
                collection_name=self.collection_name,
                reqs=[dense_search, sparse_search],
                ranker=reranker,
                limit=top_k,
                output_fields=output_fields,
            )

        return _format_search_results(self._run(_search))

    def delete(self, filter_expr: str):
        return self._run(
            lambda client: client.delete(
                collection_name=self.collection_name,
                filter=filter_expr,
            )
        )


_store: MilvusDocumentStore | None = None


def get_milvus_document_store() -> MilvusDocumentStore:
    global _store
    if _store is None:
        _store = MilvusDocumentStore()
    return _store


def _format_search_results(results) -> list[dict]:
    formatted: list[dict] = []
    for hits in results:
        for hit in hits:
            entity = hit.get("entity", {}) if isinstance(hit, dict) else {}
            formatted.append({
                "id": hit.get("id"),
                "text": hit.get("text", entity.get("text", "")),
                "filename": hit.get("filename", entity.get("filename", "")),
                "file_type": hit.get("file_type", entity.get("file_type", "")),
                "page_number": hit.get("page_number", entity.get("page_number", 0)),
                "chunk_id": hit.get("chunk_id", entity.get("chunk_id", "")),
                "parent_chunk_id": hit.get("parent_chunk_id", entity.get("parent_chunk_id", "")),
                "root_chunk_id": hit.get("root_chunk_id", entity.get("root_chunk_id", "")),
                "chunk_level": hit.get("chunk_level", entity.get("chunk_level", 0)),
                "chunk_idx": hit.get("chunk_idx", entity.get("chunk_idx", 0)),
                "visibility": hit.get("visibility", entity.get("visibility", "public")),
                "owner_username": hit.get("owner_username", entity.get("owner_username", "")),
                "original_filename": hit.get("original_filename", entity.get("original_filename", "")),
                "session_id": hit.get("session_id", entity.get("session_id", "")),
                "score": hit.get("distance", 0.0),
            })
    return formatted
