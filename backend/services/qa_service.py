"""Chat QA orchestration for FastAPI endpoints."""

from __future__ import annotations

import logging
import re
from collections.abc import Iterator

import py2neo

import llm_client
from backend.agents.medical_agent import run_complex_medical_agent, should_use_complex_agent
from backend.services.auth_service import AuthenticatedUser
from backend.services.intent_service import recognize_intent
from backend.services.memory_service import (
    MemoryContext,
    build_memory_context,
    build_memory_prompt_context,
    update_persistent_note,
)
from backend.services.model_service import load_ner_resources
from chat_storage import chat_storage
from config import settings
from kg_client import KGClient
from qa_pipeline import QAPromptResult, build_qa_prompt
from query_router import MEDICAL_KEYWORDS, OUT_OF_SCOPE_KEYWORDS


logger = logging.getLogger(__name__)
RECENT_MEMORY_MESSAGES = 6


def _get_kg_client() -> KGClient:
    graph = py2neo.Graph(
        settings.NEO4J_URL,
        user=settings.NEO4J_USER,
        password=settings.NEO4J_PASSWORD,
        name=settings.NEO4J_DBNAME,
    )
    return KGClient(graph)


def _extract_kg_display(prompt: str) -> str:
    knowledge = re.findall(r"<提示>(.*?)</提示>", prompt)
    return "\n".join(
        f"提示{idx + 1}, {item}"
        for idx, item in enumerate(knowledge)
        if len(item) >= 3
    )


def _build_debug(qa_result: QAPromptResult, kg_display: str) -> dict:
    return {
        "intents": qa_result.intents,
        "entities": qa_result.entities,
        "kg_knowledge": kg_display,
        "doc_knowledge": qa_result.doc_knowledge,
        "rag_trace": qa_result.rag_trace,
        "query_route": qa_result.query_route,
    }


def _merge_agent_debug(debug: dict, agent_result: dict) -> dict:
    return {
        **debug,
        "agent_trace": agent_result.get("agent_trace", {}),
        "tool_calls": agent_result.get("tool_calls", []),
        "tool_outputs": agent_result.get("tool_outputs", []),
    }


def _load_memory_context(user: AuthenticatedUser, session_id: str, message: str) -> MemoryContext:
    session_metadata = chat_storage.get_session_metadata(
        user.username,
        session_id,
        is_admin=user.is_admin,
    )
    recent_messages = chat_storage.load_recent_messages(
        user.username,
        session_id,
        limit=RECENT_MEMORY_MESSAGES,
        is_admin=user.is_admin,
    )
    return build_memory_context(
        current_question=message,
        recent_messages=recent_messages,
        persistent_note=session_metadata.get("persistent_note", ""),
    )


def _apply_memory_to_prompt(qa_result: QAPromptResult, memory: MemoryContext, original_question: str) -> None:
    if qa_result.direct_answer:
        return
    memory_prefix = build_memory_prompt_context(memory, original_question)
    if memory_prefix:
        qa_result.prompt = memory_prefix + qa_result.prompt


def _build_memory_debug(memory: MemoryContext, *, updated: bool = False, new_note: str = "") -> dict:
    debug = memory.to_debug()
    debug["persistent_note_updated"] = updated
    if new_note:
        debug["persistent_note_after"] = new_note
    return debug


def _update_memory_after_answer(
    *,
    user: AuthenticatedUser,
    session_id: str,
    memory: MemoryContext,
    message: str,
    answer: str,
) -> tuple[bool, str]:
    new_note = update_persistent_note(
        old_note=memory.persistent_note,
        user_message=message,
        assistant_answer=answer,
    )
    updated = bool(new_note and new_note != memory.persistent_note)
    if updated:
        chat_storage.update_session_metadata(
            user.username,
            session_id,
            {"persistent_note": new_note},
            is_admin=user.is_admin,
        )
    return updated, new_note


def _is_obvious_out_of_scope(message: str) -> bool:
    """Fast path for clearly non-medical tasks before expensive model calls."""
    text = (message or "").strip()
    if not text:
        return False
    has_medical = any(keyword in text for keyword in MEDICAL_KEYWORDS)
    has_out_of_scope = any(keyword in text for keyword in OUT_OF_SCOPE_KEYWORDS)
    return has_out_of_scope and not has_medical


def answer_chat(
    *,
    user: AuthenticatedUser,
    message: str,
    session_id: str | None = None,
    include_debug: bool = False,
) -> dict:
    """Run the migrated chat flow and return an API-friendly response."""
    session_id = session_id or chat_storage.create_session(user.username, is_admin=user.is_admin)

    if _is_obvious_out_of_scope(message):
        chat_storage.append_message(
            user.username,
            session_id,
            "user",
            message,
            metadata={},
            is_admin=user.is_admin,
        )
        answer = "我只能回答医疗相关的问题。"
        route = {
            "route": "OUT_OF_SCOPE",
            "is_medical": False,
            "use_kg": False,
            "use_doc": False,
            "reason": "命中明显非医疗任务关键词",
        }
        chat_storage.append_message(
            user.username,
            session_id,
            "assistant",
            answer,
            metadata={
                "yitu": "",
                "prompt": "",
                "doc_prompt": "",
                "doc_references": [],
                "rag_trace": {},
                "query_route": route,
                "ent": "{}",
            },
            is_admin=user.is_admin,
        )
        return {
            "answer": answer,
            "session_id": session_id,
            "references": [],
            "route": route,
            "debug": {"query_route": route} if include_debug and user.is_admin else {},
        }

    memory = _load_memory_context(user, session_id, message)
    chat_storage.append_message(
        user.username,
        session_id,
        "user",
        message,
        metadata={"memory": _build_memory_debug(memory)},
        is_admin=user.is_admin,
    )
    effective_question = memory.standalone_question

    bert_tokenizer, bert_model, idx2tag, rule, tfidf_r, device = load_ner_resources()
    intent_response = recognize_intent(effective_question)
    qa_result = build_qa_prompt(
        intent_response,
        effective_question,
        _get_kg_client(),
        bert_model,
        bert_tokenizer,
        rule,
        tfidf_r,
        device,
        idx2tag,
        username=user.username,
        include_private_docs=True,
        session_id=session_id,
    )
    _apply_memory_to_prompt(qa_result, memory, message)

    agent_result = None
    if should_use_complex_agent(message, qa_result):
        logger.info(
            "API chat using complex medical agent: user=%s route=%s",
            user.username,
            qa_result.query_route.get("route"),
        )
        agent_result = run_complex_medical_agent(
            question=effective_question,
            username=user.username,
            session_id=session_id,
            qa_result=qa_result,
            doc_top_k=3,
        )
        answer = agent_result.get("answer", "")
        qa_result.doc_references = agent_result.get("references", qa_result.doc_references)
        qa_result.rag_trace = agent_result.get("rag_trace", qa_result.rag_trace)
    elif qa_result.direct_answer:
        answer = qa_result.direct_answer
        logger.info(
            "API chat uses direct answer without LLM: user=%s route=%s",
            user.username,
            qa_result.query_route.get("route"),
        )
    else:
        logger.info("API chat calling LLM: user=%s route=%s", user.username, qa_result.query_route.get("route"))
        answer = llm_client.generate(qa_result.prompt)

    kg_display = _extract_kg_display(qa_result.prompt)
    debug = _build_debug(qa_result, kg_display)
    if agent_result:
        debug = _merge_agent_debug(debug, agent_result)
    memory_updated, new_note = _update_memory_after_answer(
        user=user,
        session_id=session_id,
        memory=memory,
        message=message,
        answer=answer,
    )
    memory_debug = _build_memory_debug(memory, updated=memory_updated, new_note=new_note)
    debug["memory"] = memory_debug
    metadata = {
        "yitu": qa_result.intents,
        "prompt": kg_display,
        "doc_prompt": qa_result.doc_knowledge,
        "doc_references": qa_result.doc_references,
        "rag_trace": qa_result.rag_trace,
        "query_route": qa_result.query_route,
        "ent": str(qa_result.entities),
        "memory": memory_debug,
    }
    if agent_result:
        metadata.update({
            "agent_trace": agent_result.get("agent_trace", {}),
            "tool_calls": agent_result.get("tool_calls", []),
            "tool_outputs": agent_result.get("tool_outputs", []),
        })
    chat_storage.append_message(
        user.username,
        session_id,
        "assistant",
        answer,
        metadata=metadata,
        is_admin=user.is_admin,
    )

    logger.info(
        "API chat answered: user=%s admin=%s route=%s refs=%d",
        user.username,
        user.is_admin,
        qa_result.query_route.get("route"),
        len(qa_result.doc_references),
    )
    return {
        "answer": answer,
        "session_id": session_id,
        "references": qa_result.doc_references,
        "route": qa_result.query_route,
        "debug": debug if include_debug and user.is_admin else {},
    }


def stream_answer_chat(
    *,
    user: AuthenticatedUser,
    message: str,
    session_id: str | None = None,
    include_debug: bool = False,
) -> Iterator[dict]:
    """Run the chat flow and yield SSE-friendly events."""
    session_id = session_id or chat_storage.create_session(user.username, is_admin=user.is_admin)
    yield {"type": "session", "session_id": session_id}

    if _is_obvious_out_of_scope(message):
        chat_storage.append_message(
            user.username,
            session_id,
            "user",
            message,
            metadata={},
            is_admin=user.is_admin,
        )
        answer = "我只能回答医疗相关的问题。"
        route = {
            "route": "OUT_OF_SCOPE",
            "is_medical": False,
            "use_kg": False,
            "use_doc": False,
            "reason": "命中明显非医疗任务关键词",
        }
        metadata = {
            "yitu": "",
            "prompt": "",
            "doc_prompt": "",
            "doc_references": [],
            "rag_trace": {},
            "query_route": route,
            "ent": "{}",
        }
        chat_storage.append_message(
            user.username,
            session_id,
            "assistant",
            answer,
            metadata=metadata,
            is_admin=user.is_admin,
        )
        debug = {"query_route": route} if include_debug and user.is_admin else {}
        yield {"type": "metadata", "references": [], "route": route, "debug": debug}
        yield {"type": "delta", "content": answer}
        yield {
            "type": "done",
            "answer": answer,
            "session_id": session_id,
            "references": [],
            "route": route,
            "debug": debug,
        }
        return

    memory = _load_memory_context(user, session_id, message)
    chat_storage.append_message(
        user.username,
        session_id,
        "user",
        message,
        metadata={"memory": _build_memory_debug(memory)},
        is_admin=user.is_admin,
    )
    effective_question = memory.standalone_question

    yield {"type": "status", "message": "正在加载命名实体识别模型..."}
    bert_tokenizer, bert_model, idx2tag, rule, tfidf_r, device = load_ner_resources()

    yield {"type": "status", "message": "正在进行意图识别..."}
    intent_response = recognize_intent(effective_question)

    yield {"type": "status", "message": "正在检索知识图谱和个人文档..."}
    qa_result = build_qa_prompt(
        intent_response,
        effective_question,
        _get_kg_client(),
        bert_model,
        bert_tokenizer,
        rule,
        tfidf_r,
        device,
        idx2tag,
        username=user.username,
        include_private_docs=True,
        session_id=session_id,
    )
    _apply_memory_to_prompt(qa_result, memory, message)

    kg_display = _extract_kg_display(qa_result.prompt)
    debug = _build_debug(qa_result, kg_display)
    agent_result = None
    if should_use_complex_agent(message, qa_result):
        yield {"type": "status", "message": "正在调用复杂问题局部 Agent..."}
        logger.info(
            "API stream chat using complex medical agent: user=%s route=%s",
            user.username,
            qa_result.query_route.get("route"),
        )
        agent_result = run_complex_medical_agent(
            question=effective_question,
            username=user.username,
            session_id=session_id,
            qa_result=qa_result,
            doc_top_k=3,
        )
        answer = agent_result.get("answer", "")
        qa_result.doc_references = agent_result.get("references", qa_result.doc_references)
        qa_result.rag_trace = agent_result.get("rag_trace", qa_result.rag_trace)
        debug = _merge_agent_debug(debug, agent_result)
    debug["memory"] = _build_memory_debug(memory)
    response_debug = debug if include_debug and user.is_admin else {}
    yield {
        "type": "metadata",
        "references": qa_result.doc_references,
        "route": qa_result.query_route,
        "debug": response_debug,
    }

    if agent_result:
        yield {"type": "delta", "content": answer}
    elif qa_result.direct_answer:
        answer = qa_result.direct_answer
        logger.info(
            "API stream chat uses direct answer without LLM: user=%s route=%s",
            user.username,
            qa_result.query_route.get("route"),
        )
        yield {"type": "delta", "content": answer}
    else:
        yield {"type": "status", "message": "正在生成回答..."}
        logger.info("API stream chat calling LLM: user=%s route=%s", user.username, qa_result.query_route.get("route"))
        chunks: list[str] = []
        for chunk in llm_client.chat_stream(qa_result.prompt):
            chunks.append(chunk)
            yield {"type": "delta", "content": chunk}
        answer = "".join(chunks)

    memory_updated, new_note = _update_memory_after_answer(
        user=user,
        session_id=session_id,
        memory=memory,
        message=message,
        answer=answer,
    )
    memory_debug = _build_memory_debug(memory, updated=memory_updated, new_note=new_note)
    debug["memory"] = memory_debug
    response_debug = debug if include_debug and user.is_admin else {}

    metadata = {
        "yitu": qa_result.intents,
        "prompt": kg_display,
        "doc_prompt": qa_result.doc_knowledge,
        "doc_references": qa_result.doc_references,
        "rag_trace": qa_result.rag_trace,
        "query_route": qa_result.query_route,
        "ent": str(qa_result.entities),
        "memory": memory_debug,
    }
    if agent_result:
        metadata.update({
            "agent_trace": agent_result.get("agent_trace", {}),
            "tool_calls": agent_result.get("tool_calls", []),
            "tool_outputs": agent_result.get("tool_outputs", []),
        })
    chat_storage.append_message(
        user.username,
        session_id,
        "assistant",
        answer,
        metadata=metadata,
        is_admin=user.is_admin,
    )

    logger.info(
        "API stream chat answered: user=%s admin=%s route=%s refs=%d",
        user.username,
        user.is_admin,
        qa_result.query_route.get("route"),
        len(qa_result.doc_references),
    )
    yield {
        "type": "done",
        "answer": answer,
        "session_id": session_id,
        "references": qa_result.doc_references,
        "route": qa_result.query_route,
        "debug": response_debug,
    }
