"""项目集中配置。

所有外部依赖参数（Neo4j 连接、LLM 模型名、本地模型/数据路径）都通过环境变量
覆盖，未设置时使用与原代码完全一致的默认值，保证零回归。

使用方式::

    from config import settings
    print(settings.NEO4J_URL)

环境变量列表见下方常量定义；亦可参考 README 的「环境变量」章节。
"""

from __future__ import annotations

import os
from dataclasses import dataclass


def _env(name: str, default: str) -> str:
    """读取环境变量，未设置时返回 default。"""
    value = os.getenv(name)
    return value if value is not None and value != "" else default


def _env_bool(name: str, default: bool) -> bool:
    """读取布尔环境变量，支持 1/true/yes/on 和 0/false/no/off。"""
    value = os.getenv(name)
    if value is None or value == "":
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    """运行时配置容器（不可变）。"""

    # --- Neo4j ---
    NEO4J_URL: str
    NEO4J_USER: str
    NEO4J_PASSWORD: str
    NEO4J_DBNAME: str

    # --- Ollama LLM ---
    OLLAMA_QWEN_MODEL: str
    OLLAMA_LLAMA_MODEL: str
    OLLAMA_FALLBACK_MODEL: str

    # --- Cloud LLM (OpenAI-compatible) ---
    CLOUD_LLM_BASE_URL: str
    CLOUD_LLM_API_KEY: str
    CLOUD_LLM_MODEL: str
    CLOUD_LLM_TIMEOUT: float
    CLOUD_LLM_MAX_RETRIES: int
    CLOUD_LLM_RETRY_BACKOFF: float
    CLOUD_LLM_MAX_TOKENS: int
    CLOUD_LLM_TEMPERATURE: float
    CLOUD_LLM_STREAM: bool

    # --- Document RAG infrastructure ---
    POSTGRES_URL: str
    REDIS_URL: str
    MILVUS_HOST: str
    MILVUS_PORT: str
    MILVUS_COLLECTION: str
    MILVUS_TIMEOUT: float
    DENSE_EMBEDDING_DIM: int
    EMBEDDING_MODEL: str
    EMBEDDING_DEVICE: str
    RAG_UPLOAD_DIR: str
    ENABLE_MEDICAL_LLM_FALLBACK: bool

    # --- 本地模型与数据路径 ---
    NER_MODEL_NAME: str         # HuggingFace BERT 路径（chinese-roberta-wwm-ext）
    NER_CHECKPOINT: str         # 训练好的 NER 权重文件名（不含 .pt 后缀）
    DATA_DIR: str
    TMP_DIR: str
    MODEL_DIR: str

    # --- 日志 ---
    LOG_LEVEL: str


def _build_settings() -> Settings:
    return Settings(
        NEO4J_URL=_env("NEO4J_URL", "http://localhost:7474"),
        NEO4J_USER=_env("NEO4J_USER", "neo4j"),
        NEO4J_PASSWORD=_env("NEO4J_PASSWORD", ""),
        NEO4J_DBNAME=_env("NEO4J_DBNAME", "neo4j"),
        OLLAMA_QWEN_MODEL=_env("OLLAMA_QWEN_MODEL", "qwen:32b"),
        OLLAMA_LLAMA_MODEL=_env("OLLAMA_LLAMA_MODEL", "llama2-chinese:13b-chat-q8_0"),
        OLLAMA_FALLBACK_MODEL=_env("OLLAMA_FALLBACK_MODEL", "qwen:7b"),
        CLOUD_LLM_BASE_URL=_env("CLOUD_LLM_BASE_URL", ""),
        CLOUD_LLM_API_KEY=_env("CLOUD_LLM_API_KEY", ""),
        CLOUD_LLM_MODEL=_env("CLOUD_LLM_MODEL", ""),
        CLOUD_LLM_TIMEOUT=float(_env("CLOUD_LLM_TIMEOUT", "60")),
        CLOUD_LLM_MAX_RETRIES=int(_env("CLOUD_LLM_MAX_RETRIES", "3")),
        CLOUD_LLM_RETRY_BACKOFF=float(_env("CLOUD_LLM_RETRY_BACKOFF", "1")),
        CLOUD_LLM_MAX_TOKENS=int(_env("CLOUD_LLM_MAX_TOKENS", "1024")),
        CLOUD_LLM_TEMPERATURE=float(_env("CLOUD_LLM_TEMPERATURE", "0.2")),
        CLOUD_LLM_STREAM=_env_bool("CLOUD_LLM_STREAM", True),
        POSTGRES_URL=_env("POSTGRES_URL", "postgresql+psycopg2://ragqna:ragqna@localhost:15432/ragqna"),
        REDIS_URL=_env("REDIS_URL", "redis://localhost:16379/0"),
        MILVUS_HOST=_env("MILVUS_HOST", "localhost"),
        MILVUS_PORT=_env("MILVUS_PORT", "19531"),
        MILVUS_COLLECTION=_env("MILVUS_COLLECTION", "ragqna_documents"),
        MILVUS_TIMEOUT=float(_env("MILVUS_TIMEOUT", "30")),
        DENSE_EMBEDDING_DIM=int(_env("DENSE_EMBEDDING_DIM", "1024")),
        EMBEDDING_MODEL=_env("EMBEDDING_MODEL", "model/bge-m3"),
        EMBEDDING_DEVICE=_env("EMBEDDING_DEVICE", "cpu"),
        RAG_UPLOAD_DIR=_env("RAG_UPLOAD_DIR", "data/documents"),
        ENABLE_MEDICAL_LLM_FALLBACK=_env_bool("ENABLE_MEDICAL_LLM_FALLBACK", True),
        NER_MODEL_NAME=_env("NER_MODEL_NAME", "model/chinese-roberta-wwm-ext"),
        NER_CHECKPOINT=_env("NER_CHECKPOINT", "best_roberta_rnn_model_ent_aug"),
        DATA_DIR=_env("DATA_DIR", "data"),
        TMP_DIR=_env("TMP_DIR", "tmp_data"),
        MODEL_DIR=_env("MODEL_DIR", "model"),
        LOG_LEVEL=_env("LOG_LEVEL", "INFO"),
    )


# 全局单例：模块导入时即冻结一份当前环境变量快照
settings: Settings = _build_settings()
