"""SuperMew 风格的 LangGraph 文档 RAG pipeline。

参考 SuperMew 的 ``backend/rag/pipeline.py``：

    retrieve_initial -> grade_documents -> rewrite_question -> retrieve_expanded -> auto_merge

本模块保留 ``run_document_rag`` 对外接口，内部用 LangGraph 编排文档检索状态图。
"""

from __future__ import annotations

import logging
import re
from typing import Any

from langgraph.graph import END, StateGraph
from typing_extensions import TypedDict

import llm_client

logger = logging.getLogger(__name__)


class DocumentRAGState(TypedDict, total=False):
    question: str
    query: str
    filter_expr: str
    top_k: int
    docs: list[dict]
    pre_merge_docs: list[dict]
    context: str
    route: str
    expanded_query: str
    step_back_question: str
    step_back_answer: str
    rag_trace: dict[str, Any]


def _format_docs(docs: list[dict]) -> str:
    """与 SuperMew 的 _format_docs 对齐：把检索结果变成可读上下文。"""
    if not docs:
        return ""
    chunks = []
    for i, doc in enumerate(docs, 1):
        source = doc.get("filename", "Unknown")
        page = doc.get("page_number", "N/A")
        level = doc.get("chunk_level", 0)
        text = doc.get("text", "")
        chunks.append(f"[{i}] {source} (Page {page}, L{level}):\n{text}")
    return "\n\n---\n\n".join(chunks)


def _dedupe_documents(docs: list[dict]) -> list[dict]:
    seen: set[str] = set()
    deduped: list[dict] = []
    for doc in docs:
        key = doc.get("chunk_id") or f"{doc.get('filename')}::{doc.get('text', '')[:80]}"
        if key in seen:
            continue
        seen.add(key)
        deduped.append(doc)
    return deduped


def _query_terms(text: str) -> set[str]:
    """用于轻量相关性评分的关键词集合。"""
    text = text.lower()
    chinese_terms: set[str] = set()
    for span in re.findall(r"[\u4e00-\u9fff]{2,}", text):
        chinese_terms.add(span)
        max_ngram = min(6, len(span))
        for size in range(2, max_ngram + 1):
            for start in range(0, len(span) - size + 1):
                chinese_terms.add(span[start:start + size])
    english = re.findall(r"[a-zA-Z]{2,}", text)
    return chinese_terms | set(english)


def _candidate_top_k(top_k: int) -> int:
    return max(top_k * 3, top_k)


def _merge_trace(state: DocumentRAGState, update: dict[str, Any]) -> dict[str, Any]:
    return {**(state.get("rag_trace") or {}), **update}


def retrieve_initial(state: DocumentRAGState) -> DocumentRAGState:
    """初始检索，对应 SuperMew 的 retrieve_initial。"""
    from rag.retriever import DocumentRetriever

    query = state["question"]
    top_k = int(state.get("top_k", 3) or 3)
    filter_expr = state.get("filter_expr", "")
    candidate_k = _candidate_top_k(top_k)
    docs = DocumentRetriever().retrieve(
        query,
        top_k=candidate_k,
        filter_expr=filter_expr,
        auto_merge=False,
    )
    visible_docs = docs[:top_k]
    rag_trace = _merge_trace(state, {
        "pipeline": "langgraph_retrieve_grade_rewrite_retrieve_auto_merge",
        "retrieval_stage": "initial",
        "initial_query": query,
        "initial_count": len(docs),
        "initial_retrieved_chunks": docs,
        "filter_expr": filter_expr,
        "top_k": top_k,
        "candidate_top_k": candidate_k,
    })
    return {
        "query": query,
        "docs": visible_docs,
        "pre_merge_docs": docs,
        "context": _format_docs(visible_docs),
        "rag_trace": rag_trace,
    }


def grade_documents(state: DocumentRAGState) -> DocumentRAGState:
    """轻量相关性判断，对应 SuperMew 的 grade_documents_node。

    SuperMew 使用 LLM structured output 给 yes/no。这里先用规则评分：
    - 没有文档：rewrite
    - 最高 score 太低且关键词无交集：rewrite
    - 否则认为 initial 检索可用
    """
    docs = state.get("docs") or []
    if not docs:
        route = "rewrite_question"
        return {
            "route": route,
            "rag_trace": _merge_trace(state, {
                "grade_score": "no",
                "grade_route": route,
                "grade_reason": "initial retrieval returned no documents",
                "rewrite_needed": True,
            }),
        }

    query_terms = _query_terms(state["question"])
    context_terms = _query_terms(state.get("context", ""))
    overlap = query_terms & context_terms
    best_score = max(float(doc.get("score", 0) or 0) for doc in docs)

    relevant = bool(overlap) or best_score >= 0.2
    route = "generate_answer" if relevant else "rewrite_question"
    return {
        "route": route,
        "rag_trace": _merge_trace(state, {
            "grade_score": "yes" if relevant else "no",
            "grade_route": route,
            "grade_reason": (
                f"keyword_overlap={len(overlap)}, best_score={best_score:.4f}"
            ),
            "rewrite_needed": not relevant,
        }),
    }


def _generate_step_back_question(question: str) -> str:
    """借鉴 SuperMew step_back_expand：生成更概括的退步问题。"""
    prompt = (
        "请将用户的具体问题抽象成更高层次、更概括的退步问题，"
        "用于检索相关医学背景资料。只输出一个问题，不要解释。\n"
        f"用户问题：{question}"
    )
    try:
        return llm_client.generate(prompt).strip()
    except Exception:
        logger.exception("Step-back question generation failed")
        return ""


def _answer_step_back_question(step_back_question: str) -> str:
    if not step_back_question:
        return ""
    prompt = (
        "请简要回答以下医学退步问题，提供通用背景知识，"
        "控制在120字以内。只输出答案，不要解释过程。\n"
        f"退步问题：{step_back_question}"
    )
    try:
        return llm_client.generate(prompt).strip()
    except Exception:
        logger.exception("Step-back answer generation failed")
        return ""


def rewrite_question(state: DocumentRAGState) -> DocumentRAGState:
    """生成扩展查询，对应 SuperMew 的 rewrite_question_node。"""
    question = state["question"]
    step_back_question = _generate_step_back_question(question)
    step_back_answer = _answer_step_back_question(step_back_question)
    if step_back_question or step_back_answer:
        expanded_query = (
            f"{question}\n\n"
            f"退步问题：{step_back_question}\n"
            f"退步问题答案：{step_back_answer}"
        )
    else:
        expanded_query = question

    return {
        "expanded_query": expanded_query,
        "step_back_question": step_back_question,
        "step_back_answer": step_back_answer,
        "rag_trace": _merge_trace(state, {
            "rewrite_strategy": "step_back",
            "expanded_query": expanded_query,
            "step_back_question": step_back_question,
            "step_back_answer": step_back_answer,
        }),
    }


def retrieve_expanded(state: DocumentRAGState) -> DocumentRAGState:
    """用扩展查询二次检索，对应 SuperMew 的 retrieve_expanded。"""
    from rag.retriever import DocumentRetriever

    top_k = int(state.get("top_k", 3) or 3)
    filter_expr = state.get("filter_expr", "")
    candidate_k = _candidate_top_k(top_k)
    expanded_query = state.get("expanded_query") or state["question"]
    expanded_docs = DocumentRetriever().retrieve(
        expanded_query,
        top_k=candidate_k,
        filter_expr=filter_expr,
        auto_merge=False,
    )
    pre_merge_docs = _dedupe_documents((state.get("pre_merge_docs") or []) + expanded_docs)
    visible_docs = pre_merge_docs[:top_k]
    return {
        "docs": visible_docs,
        "pre_merge_docs": pre_merge_docs,
        "context": _format_docs(visible_docs),
        "rag_trace": _merge_trace(state, {
            "retrieval_stage": "expanded",
            "expanded_count": len(expanded_docs),
            "expanded_retrieved_chunks": expanded_docs,
        }),
    }


def auto_merge(state: DocumentRAGState) -> DocumentRAGState:
    """把候选 L3 叶子块提升为 L2/L1 父块，对应 Auto-merging 节点。"""
    from rag.retriever import DocumentRetriever

    top_k = int(state.get("top_k", 3) or 3)
    candidates = state.get("pre_merge_docs") or state.get("docs") or []
    retriever = DocumentRetriever()
    merged_docs = retriever._auto_merge(candidates) if candidates else []
    docs = (merged_docs or candidates)[:top_k]
    return {
        "docs": docs,
        "context": _format_docs(docs),
        "rag_trace": _merge_trace(state, {
            "auto_merge_stage": "auto_merge",
            "auto_merge_enabled": True,
            "auto_merge_applied": any(doc.get("auto_merged") for doc in docs),
            "pre_merge_count": len(candidates),
            "post_merge_count": len(merged_docs),
            "final_count": len(docs),
            "retrieved_chunks": docs,
        }),
    }


def _route_after_initial(state: DocumentRAGState) -> str:
    if state.get("docs"):
        return "grade_documents"
    return "rewrite_question"


def _route_after_grade(state: DocumentRAGState) -> str:
    if state.get("route") == "rewrite_question":
        return "rewrite_question"
    return "auto_merge"


def _build_document_rag_graph():
    graph = StateGraph(DocumentRAGState)
    graph.add_node("retrieve_initial", retrieve_initial)
    graph.add_node("grade_documents", grade_documents)
    graph.add_node("rewrite_question", rewrite_question)
    graph.add_node("retrieve_expanded", retrieve_expanded)
    graph.add_node("auto_merge", auto_merge)

    graph.set_entry_point("retrieve_initial")
    graph.add_conditional_edges(
        "retrieve_initial",
        _route_after_initial,
        {
            "grade_documents": "grade_documents",
            "rewrite_question": "rewrite_question",
        },
    )
    graph.add_conditional_edges(
        "grade_documents",
        _route_after_grade,
        {
            "rewrite_question": "rewrite_question",
            "auto_merge": "auto_merge",
        },
    )
    graph.add_edge("rewrite_question", "retrieve_expanded")
    graph.add_edge("retrieve_expanded", "auto_merge")
    graph.add_edge("auto_merge", END)
    return graph.compile()


_DOCUMENT_RAG_GRAPH = None


def get_document_rag_graph():
    """Return the compiled document RAG graph singleton."""
    global _DOCUMENT_RAG_GRAPH
    if _DOCUMENT_RAG_GRAPH is None:
        _DOCUMENT_RAG_GRAPH = _build_document_rag_graph()
    return _DOCUMENT_RAG_GRAPH


def run_document_rag(question: str, top_k: int = 3, filter_expr: str = "") -> dict:
    """运行 LangGraph 文档 RAG pipeline，返回 docs/context/rag_trace。"""
    state: DocumentRAGState = {
        "question": question,
        "query": question,
        "top_k": top_k,
        "filter_expr": filter_expr,
        "docs": [],
        "pre_merge_docs": [],
        "context": "",
        "route": "",
        "expanded_query": "",
        "step_back_question": "",
        "step_back_answer": "",
        "rag_trace": {},
    }
    try:
        result = get_document_rag_graph().invoke(state)
        return {
            "docs": result.get("docs", []),
            "context": result.get("context", ""),
            "rag_trace": result.get("rag_trace", {}),
        }
    except Exception as exc:
        logger.exception("Document RAG pipeline failed")
        return {
            "docs": [],
            "context": "",
            "rag_trace": {
                "pipeline": "langgraph_retrieve_grade_rewrite_retrieve_auto_merge",
                "retrieval_stage": "failed",
                "error": str(exc),
                "retrieved_chunks": [],
                "final_count": 0,
            },
        }
