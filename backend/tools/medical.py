"""LangChain tools for the medical KG and conversation-scoped document RAG."""

from __future__ import annotations

import json
import logging
import random
import re
from typing import Any

import py2neo
from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

import ner_model as ner
from backend.services.intent_service import recognize_intent
from backend.services.model_service import load_ner_resources
from config import settings
from intent_router import execute_intents
from kg_client import KGClient
from qa_pipeline import build_document_filter, build_document_prompt
from query_router import QueryRoute, route_query_with_llm
from rag.pipeline import run_document_rag

from backend.tools.context import record_rag_trace, record_tool_call


logger = logging.getLogger(__name__)


def _to_json(data: dict[str, Any]) -> str:
    return json.dumps(data, ensure_ascii=False)


def _parse_entities_json(entities_json: str = "") -> dict[str, str]:
    if not entities_json.strip():
        return {}
    try:
        parsed = json.loads(entities_json)
    except json.JSONDecodeError:
        return {}
    if not isinstance(parsed, dict):
        return {}
    return {str(key): str(value) for key, value in parsed.items() if value}


def _get_kg_client() -> KGClient:
    graph = py2neo.Graph(
        settings.NEO4J_URL,
        user=settings.NEO4J_USER,
        password=settings.NEO4J_PASSWORD,
        name=settings.NEO4J_DBNAME,
    )
    return KGClient(graph)


def _extract_kg_display(prompt: str) -> str:
    knowledge = re.findall(r"<提示>(.*?)</提示>", prompt or "")
    return "\n".join(
        f"提示{idx + 1}, {item}"
        for idx, item in enumerate(knowledge)
        if len(item) >= 3
    )


def run_medical_scope_check(
    query: str,
    intent_response: str = "",
    entities: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Check whether a question is medical and which evidence source fits."""
    route = route_query_with_llm(query, intent_response, entities or {})
    result = {
        "tool_name": "medical_scope_check",
        "query": query,
        "route": route.to_dict(),
    }
    record_tool_call(
        "medical_scope_check",
        {
            "query": query,
            "intent_response": intent_response,
            "entities": entities or {},
        },
        result,
    )
    return result


def _medical_scope_check_tool(query: str, intent_response: str = "", entities_json: str = "") -> str:
    entities = _parse_entities_json(entities_json)
    return _to_json(run_medical_scope_check(query, intent_response, entities))


def run_search_medical_kg(
    query: str,
    intent_response: str = "",
) -> dict[str, Any]:
    """Run the existing NER, Query Router and KG intent executor as a tool."""
    bert_tokenizer, bert_model, idx2tag, rule, tfidf_r, device = load_ner_resources()
    entities = ner.get_ner_result(bert_model, bert_tokenizer, query, rule, tfidf_r, device, idx2tag)
    intent_text = intent_response or recognize_intent(query)
    route: QueryRoute = route_query_with_llm(query, intent_text, entities)

    kg_knowledge = ""
    kg_display = ""
    intent_names: list[str] = []
    inferred_entities = dict(entities)

    if route.route != "OUT_OF_SCOPE" and route.use_kg:
        kg = _get_kg_client()
        if "疾病症状" in inferred_entities and "疾病" not in inferred_entities:
            diseases = kg.get_diseases_by_symptom(inferred_entities["疾病症状"])
            if diseases:
                inferred_entities["疾病"] = random.choice(diseases)
                all_diseases = "、".join(diseases)
                kg_knowledge += (
                    f"<提示>用户有{inferred_entities['疾病症状']}的情况，"
                    f"知识库推测其可能是得了{all_diseases}。请注意这只是一个推测，"
                    "你需要明确告知用户这一点。</提示>"
                )

        intent_prompt, intent_names = execute_intents(intent_text, inferred_entities, kg)
        kg_knowledge += intent_prompt
        kg_display = _extract_kg_display(kg_knowledge)

    result = {
        "tool_name": "search_medical_kg",
        "query": query,
        "route": route.to_dict(),
        "intents": intent_names,
        "intent_response": intent_text,
        "entities": inferred_entities,
        "kg_knowledge": kg_knowledge,
        "kg_display": kg_display,
        "found": bool(kg_knowledge.strip()),
    }
    record_tool_call(
        "search_medical_kg",
        {
            "query": query,
            "intent_response": intent_response,
        },
        result,
    )
    return result


def _search_medical_kg_tool(query: str, intent_response: str = "") -> str:
    return _to_json(run_search_medical_kg(query, intent_response))


def run_search_conversation_documents(
    query: str,
    username: str,
    session_id: str,
    top_k: int = 3,
    include_private_docs: bool = True,
) -> dict[str, Any]:
    """Search documents scoped to the current user and conversation."""
    filter_expr = build_document_filter(username, include_private_docs, session_id)
    rag_result = run_document_rag(query, top_k=top_k, filter_expr=filter_expr)
    docs = rag_result.get("docs", []) if isinstance(rag_result, dict) else []
    rag_trace = rag_result.get("rag_trace", {}) if isinstance(rag_result, dict) else {}
    doc_prompt, doc_knowledge, references = build_document_prompt(docs)

    result = {
        "tool_name": "search_conversation_documents",
        "query": query,
        "username": username,
        "session_id": session_id,
        "top_k": top_k,
        "filter_expr": filter_expr,
        "docs": docs,
        "doc_prompt": doc_prompt,
        "doc_knowledge": doc_knowledge,
        "references": references,
        "rag_trace": rag_trace,
        "found": bool(docs),
    }
    record_rag_trace(rag_trace)
    record_tool_call(
        "search_conversation_documents",
        {
            "query": query,
            "username": username,
            "session_id": session_id,
            "top_k": top_k,
            "include_private_docs": include_private_docs,
        },
        result,
    )
    return result


def _search_conversation_documents_tool(
    query: str,
    username: str,
    session_id: str,
    top_k: int = 3,
    include_private_docs: bool = True,
) -> str:
    return _to_json(
        run_search_conversation_documents(
            query=query,
            username=username,
            session_id=session_id,
            top_k=top_k,
            include_private_docs=include_private_docs,
        )
    )


class MedicalScopeCheckArgs(BaseModel):
    query: str = Field(..., description="User question to route and scope-check.")
    intent_response: str = Field(default="", description="Optional existing KG intent response.")
    entities_json: str = Field(default="", description="Optional JSON object of recognized medical entities.")


class SearchMedicalKGArgs(BaseModel):
    query: str = Field(..., description="Medical question to search in the Neo4j knowledge graph.")
    intent_response: str = Field(default="", description="Optional existing KG intent response.")


class SearchConversationDocumentsArgs(BaseModel):
    query: str = Field(..., description="Question to search in current conversation documents.")
    username: str = Field(..., description="Authenticated username used for document isolation.")
    session_id: str = Field(..., description="Current chat session id used for document isolation.")
    top_k: int = Field(default=3, ge=1, le=10, description="Number of document chunks to return.")
    include_private_docs: bool = Field(default=True, description="Whether to include private scoped documents.")


medical_scope_check = StructuredTool.from_function(
    func=_medical_scope_check_tool,
    name="medical_scope_check",
    description=(
        "Check whether a question is in the medical scope and whether KG, "
        "conversation documents, or both should be used."
    ),
    args_schema=MedicalScopeCheckArgs,
)

search_medical_kg = StructuredTool.from_function(
    func=_search_medical_kg_tool,
    name="search_medical_kg",
    description=(
        "Search the Neo4j medical knowledge graph using the existing NER, "
        "intent recognition and Query Router logic."
    ),
    args_schema=SearchMedicalKGArgs,
)

search_conversation_documents = StructuredTool.from_function(
    func=_search_conversation_documents_tool,
    name="search_conversation_documents",
    description=(
        "Search documents uploaded in the current conversation. The caller must "
        "provide username and session_id so Milvus filtering preserves isolation."
    ),
    args_schema=SearchConversationDocumentsArgs,
)


MEDICAL_TOOLS = [
    medical_scope_check,
    search_medical_kg,
    search_conversation_documents,
]
