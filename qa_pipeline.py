"""问答证据组装管线。

阶段 3 目标：在现有 KG 查询基础上接入文档 RAG 检索。
本模块只负责组装 prompt 和调度检索，不直接生成最终回答。
"""

from __future__ import annotations

import logging
import random
from dataclasses import dataclass
from typing import Dict, List

import ner_model as ner

from config import settings
from intent_router import execute_intents
from kg_client import KGClient
from query_router import QueryRoute, route_query_with_llm
from rag.pipeline import run_document_rag

logger = logging.getLogger(__name__)


@dataclass
class QAPromptResult:
    prompt: str
    intents: str
    entities: Dict[str, str]
    kg_knowledge: str
    doc_knowledge: str
    doc_results: List[dict]
    doc_references: List[dict]
    rag_trace: dict
    query_route: dict
    direct_answer: str = ""


def _compact_text(text: str, limit: int = 180) -> str:
    """把文档片段压成适合 UI 展示的一小段摘要。"""
    text = " ".join((text or "").split())
    if len(text) <= limit:
        return text
    return f"{text[:limit].rstrip()}..."


def _has_meaningful_kg_knowledge(text: str) -> bool:
    """KG 返回“图谱中无信息”时不算有效证据。"""
    text = (text or "").strip()
    if not text:
        return False
    prompt_count = text.count("<提示>")
    no_info_count = text.count("图谱中无信息，查找失败。")
    return prompt_count == 0 or no_info_count < prompt_count


def build_document_prompt(doc_results: List[dict]) -> tuple[str, str, List[dict]]:
    """把文档检索结果转换为 LLM prompt、管理员调试文本和用户引用来源。"""
    if not doc_results:
        return "", "", []

    prompt_parts: list[str] = []
    display_parts: list[str] = []
    references: list[dict] = []
    seen_reference_keys: set[tuple[str, int, str]] = set()
    for idx, item in enumerate(doc_results, 1):
        filename = item.get("original_filename") or item.get("filename", "未知文档")
        page = item.get("page_number", 0)
        score = item.get("score", 0.0)
        level = item.get("chunk_level", 0)
        merge_note = ""
        if item.get("auto_merged"):
            merge_note = f" auto-merged={item.get('merge_level', '')}"
        text = item.get("text", "")
        if not text:
            continue
        prompt_parts.append(
            f"<文档证据>来源：{filename}，页码：{page}，分块层级：L{level}，相关度：{score:.4f}。内容：{text}</文档证据>"
        )
        display_parts.append(
            f"文档{idx}: {filename} page={page} level=L{level} score={score:.4f}{merge_note}\n{text}"
        )
        reference_key = (filename, int(page or 0), item.get("chunk_id", ""))
        if reference_key in seen_reference_keys:
            continue
        seen_reference_keys.add(reference_key)
        references.append({
            "index": len(references) + 1,
            "filename": filename,
            "page_number": page,
            "score": round(float(score or 0), 4),
            "chunk_level": level,
            "auto_merged": bool(item.get("auto_merged")),
            "merge_level": item.get("merge_level", ""),
            "chunk_id": item.get("chunk_id", ""),
            "snippet": _compact_text(text),
        })
    return "".join(prompt_parts), "\n\n".join(display_parts), references


def _escape_milvus_string(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"')


def build_document_filter(username: str = "", include_private: bool = True, session_id: str = "") -> str:
    """构造 Milvus 文档权限过滤表达式。"""
    if username and include_private and session_id:
        safe_username = _escape_milvus_string(username)
        safe_session_id = _escape_milvus_string(session_id)
        return f'owner_username == "{safe_username}" and session_id == "{safe_session_id}"'
    return 'owner_username == "__no_user__"'


def build_qa_prompt(
    response: str,
    query: str,
    client,
    bert_model,
    bert_tokenizer,
    rule,
    tfidf_r,
    device,
    idx2tag,
    *,
    doc_top_k: int = 3,
    username: str = "",
    include_private_docs: bool = True,
    session_id: str = "",
) -> QAPromptResult:
    """根据意图、NER、KG 和文档 RAG 结果组装最终 prompt。"""
    entities = ner.get_ner_result(bert_model, bert_tokenizer, query, rule, tfidf_r, device, idx2tag)
    kg = client if isinstance(client, KGClient) else KGClient(client)
    query_route: QueryRoute = route_query_with_llm(query, response, entities)
    if query_route.route == "OUT_OF_SCOPE":
        direct_answer = "我只能回答医疗相关的问题。"
        prompt = f"<指令>{direct_answer}</指令><用户问题>{query}</用户问题>"
        return QAPromptResult(
            prompt=prompt,
            intents="",
            entities=entities,
            kg_knowledge="",
            doc_knowledge="",
            doc_results=[],
            doc_references=[],
            rag_trace={},
            query_route=query_route.to_dict(),
            direct_answer=direct_answer,
        )

    intents: List[str] = []
    prompt = "<指令>你是一个医疗问答机器人，你需要根据给定的提示、知识图谱和文档证据回答用户的问题。</指令>"
    prompt += "<指令>请你仅针对医疗类问题提供简洁和专业的回答。如果问题不是医疗相关的，你一定要回答“我只能回答医疗相关的问题。”，以明确告知你的回答限制。</指令>"

    if query_route.use_kg and '疾病症状' in entities and '疾病' not in entities:
        res = kg.get_diseases_by_symptom(entities['疾病症状'])
        if len(res) > 0:
            entities['疾病'] = random.choice(res)
            all_en = "、".join(res)
            prompt += f"<提示>用户有{entities['疾病症状']}的情况，知识库推测其可能是得了{all_en}。请注意这只是一个推测，你需要明确告知用户这一点。</提示>"

    pre_len = len(prompt)
    kg_knowledge = ""
    if query_route.use_kg:
        intent_prompt, intent_names = execute_intents(response, entities, kg)
        prompt += intent_prompt
        intents.extend(intent_names)
        kg_knowledge = intent_prompt

    doc_results: List[dict] = []
    doc_prompt = ""
    doc_knowledge = ""
    doc_references: List[dict] = []
    rag_trace = {}
    if query_route.use_doc:
        try:
            rag_result = run_document_rag(
                query,
                top_k=doc_top_k,
                filter_expr=build_document_filter(username, include_private_docs, session_id),
            )
            doc_results = rag_result.get("docs", [])
            rag_trace = rag_result.get("rag_trace", {})
            doc_prompt, doc_knowledge, doc_references = build_document_prompt(doc_results)
            prompt += doc_prompt
        except Exception:
            logger.exception("Document RAG retrieve failed; continue with KG-only prompt")

    no_retrieved_evidence = not _has_meaningful_kg_knowledge(kg_knowledge) and not doc_prompt.strip()
    if no_retrieved_evidence and settings.ENABLE_MEDICAL_LLM_FALLBACK:
        prompt += (
            "<提示>知识图谱和当前对话文档均未检索到可用证据。</提示>"
            "<指令>请先判断用户问题是否属于医疗健康相关问题。"
            "如果不是医疗健康相关问题，只回答“我只能回答医疗相关的问题。”。"
            "如果是医疗健康相关问题，可以基于通用医学知识给出谨慎、简洁的科普性回答。"
            "不要替代医生诊断，不要给出确定诊断，不要给出处方剂量。"
            "如果涉及急症、严重症状、检查异常、用药风险或病情变化，请建议及时就医。"
            "如果用户问题依赖某篇文档、报告或上传资料，而当前没有检索到文档证据，不要编造文档内容，应说明未检索到可用文档依据。</指令>"
        )
    elif no_retrieved_evidence:
        prompt += "<提示>提示：知识库和文档库均无相关信息！请你直接回答“根据已知信息无法回答该问题”！</提示>"

    prompt += f"<用户问题>{query}</用户问题>"
    if no_retrieved_evidence and settings.ENABLE_MEDICAL_LLM_FALLBACK:
        prompt += (
            "<注意>当前没有知识图谱或文档证据。你的第一步是判断问题是否医疗健康相关；"
            "只有确认医疗相关时，才允许使用通用医学知识做安全科普回答。</注意>"
        )
    else:
        prompt += "<注意>现在你已经知道给定的“<提示></提示>”、“<文档证据></文档证据>”和“<用户问题></用户问题>”了,你要极其认真的判断证据里是否有用户问题所需的信息，如果没有相关信息，你必须直接回答“根据已知信息无法回答该问题”。</注意>"
        prompt += "<注意>你一定要再次检查你的回答是否完全基于提示和文档证据的内容，不可产生证据之外的答案。换而言之，你的任务是根据用户的问题，将证据整理成有条理、有逻辑的语句。</注意>"
        prompt += "<注意>你必须充分利用证据中的知识，不可遗漏重要信息。你回答的任何一句话必须在证据中有所体现！如果根据证据无法给出答案，你必须回答“根据已知信息无法回答该问题”。</注意>"

    logger.debug("qa prompt: %s", prompt)
    rag_trace = {
        **rag_trace,
        "llm_medical_fallback": {
            "enabled": settings.ENABLE_MEDICAL_LLM_FALLBACK,
            "used_in_prompt": bool(no_retrieved_evidence and settings.ENABLE_MEDICAL_LLM_FALLBACK),
            "no_retrieved_evidence": no_retrieved_evidence,
        },
    }
    return QAPromptResult(
        prompt=prompt,
        intents="、".join(intents),
        entities=entities,
        kg_knowledge=kg_knowledge,
        doc_knowledge=doc_knowledge,
        doc_results=doc_results,
        doc_references=doc_references,
        rag_trace=rag_trace,
        query_route=query_route.to_dict(),
    )
