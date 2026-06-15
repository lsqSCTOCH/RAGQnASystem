"""A narrow, medical-only local agent for complex questions.

This is intentionally not a global replacement for the existing Query Router
and fixed KG/RAG pipeline. It is only invoked after the outer router has
accepted a medical question and the question looks like it needs coordinated
document + KG evidence.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any

import llm_client
from backend.tools import (
    get_tool_context,
    medical_scope_check,
    reset_tool_context,
    search_conversation_documents,
    search_medical_kg,
)
from qa_pipeline import QAPromptResult


logger = logging.getLogger(__name__)


COMPLEX_AGENT_PATTERNS = (
    r"结合.*(报告|文档|资料|上传|知识图谱|知识库)",
    r"(报告|文档|资料|上传).*(结合|补充|知识图谱|知识库)",
    r"同时参考",
    r"综合(分析|判断|总结)",
    r"(报告|检查|检验|化验).*异常项",
    r"异常项.*(注意事项|建议|分析)",
    r"总结.*(补充|相关疾病|知识库|知识图谱)",
    r"(文档|报告).*(注意事项|风险|建议)",
)


def should_use_complex_agent(message: str, qa_result: QAPromptResult) -> bool:
    """Return True only for complex medical questions that benefit from tools."""
    route = qa_result.query_route or {}
    if route.get("route") == "OUT_OF_SCOPE" or not route.get("is_medical", True):
        return False

    text = (message or "").strip()
    if not text:
        return False

    has_complex_signal = any(re.search(pattern, text) for pattern in COMPLEX_AGENT_PATTERNS)
    if not has_complex_signal:
        return False

    return bool(route.get("use_doc") or route.get("route") == "HYBRID")


def _compact_text(text: str, limit: int = 6000) -> str:
    text = text or ""
    if len(text) <= limit:
        return text
    return f"{text[:limit].rstrip()}\n...(内容已截断)"


def _invoke_json_tool(tool, args: dict[str, Any]) -> dict[str, Any]:
    """Invoke a LangChain StructuredTool and parse its JSON string result."""
    raw = tool.invoke(args)
    if isinstance(raw, dict):
        return raw
    if not isinstance(raw, str):
        return {"raw_output": raw}
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return {"raw_output": raw}
    return parsed if isinstance(parsed, dict) else {"raw_output": parsed}


def _build_agent_prompt(
    *,
    question: str,
    scope_result: dict[str, Any],
    kg_result: dict[str, Any] | None,
    doc_result: dict[str, Any] | None,
) -> str:
    kg_knowledge = (kg_result or {}).get("kg_display") or (kg_result or {}).get("kg_knowledge") or ""
    doc_knowledge = (doc_result or {}).get("doc_knowledge") or ""
    references = (doc_result or {}).get("references") or []
    return (
        "<指令>你是一个医疗问答局部 Agent，只能回答医疗健康相关问题。</指令>"
        "<指令>你必须优先基于工具返回的知识图谱证据和当前对话文档证据回答。"
        "如果证据不足，请明确说明不足，不要编造报告内容、诊断或处方剂量。"
        "涉及急症、严重症状、检查异常、用药风险或病情变化时，建议及时就医。</指令>"
        f"<用户问题>{question}</用户问题>"
        f"<范围判断>{json.dumps(scope_result, ensure_ascii=False)}</范围判断>"
        f"<知识图谱证据>{_compact_text(kg_knowledge)}</知识图谱证据>"
        f"<文档证据>{_compact_text(doc_knowledge)}</文档证据>"
        f"<文档引用>{json.dumps(references, ensure_ascii=False)}</文档引用>"
        "<输出要求>请给出结构清晰、简洁专业的中文回答。"
        "如果同时使用了文档和知识图谱，请分清哪些来自报告/文档，哪些是知识库补充。"
        "不要透露内部工具调用过程。</输出要求>"
    )


def run_complex_medical_agent(
    *,
    question: str,
    username: str,
    session_id: str,
    qa_result: QAPromptResult,
    doc_top_k: int = 3,
) -> dict[str, Any]:
    """Run a non-streaming local agent over the first-stage tools."""
    reset_tool_context()
    route = qa_result.query_route or {}
    scope_result = _invoke_json_tool(
        medical_scope_check,
        {
            "query": question,
            "intent_response": qa_result.intents,
            "entities_json": json.dumps(qa_result.entities, ensure_ascii=False),
        },
    )

    if scope_result.get("route", {}).get("route") == "OUT_OF_SCOPE":
        answer = "我只能回答医疗相关的问题。"
        tool_context = get_tool_context(clear=True)
        return {
            "answer": answer,
            "references": [],
            "rag_trace": {},
            "agent_trace": {
                "agent_used": True,
                "agent_name": "complex_medical_local_agent",
                "stopped_by_scope_check": True,
            },
            "tool_calls": tool_context.get("tool_calls", []),
            "tool_outputs": tool_context.get("tool_outputs", []),
        }

    use_doc = bool(route.get("use_doc", True))
    use_kg = bool(route.get("use_kg", True) or route.get("route") in {"DOC_ONLY", "HYBRID"})
    kg_result = (
        _invoke_json_tool(
            search_medical_kg,
            {
                "query": question,
                "intent_response": qa_result.intents,
            },
        )
        if use_kg
        else None
    )
    doc_result = (
        _invoke_json_tool(
            search_conversation_documents,
            {
                "query": question,
                "username": username,
                "session_id": session_id,
                "top_k": doc_top_k,
                "include_private_docs": True,
            },
        )
        if use_doc
        else None
    )

    prompt = _build_agent_prompt(
        question=question,
        scope_result=scope_result,
        kg_result=kg_result,
        doc_result=doc_result,
    )
    logger.info("Complex medical agent calling LLM: user=%s session=%s", username, session_id)
    answer = llm_client.generate(prompt)
    tool_context = get_tool_context(clear=True)
    references = (doc_result or {}).get("references") or []
    rag_trace = (doc_result or {}).get("rag_trace") or {}
    agent_trace = {
        "agent_used": True,
        "agent_name": "complex_medical_local_agent",
        "route": route,
        "tools": [item.get("name") for item in tool_context.get("tool_calls", [])],
        "kg_found": bool((kg_result or {}).get("found")),
        "doc_found": bool((doc_result or {}).get("found")),
        "non_streaming": True,
    }
    return {
        "answer": answer,
        "references": references,
        "rag_trace": rag_trace,
        "agent_trace": agent_trace,
        "tool_calls": tool_context.get("tool_calls", []),
        "tool_outputs": tool_context.get("tool_outputs", []),
    }
