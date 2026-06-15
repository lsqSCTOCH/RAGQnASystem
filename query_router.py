"""用户问题路由：医疗范围识别 + KG / 文档 RAG / 混合路由。

这一层借鉴 SuperMew 的工具选择思想：不要所有问题都固定走同一条链路，
而是在进入 KG、文档 RAG 和最终 LLM 前先做一次轻量路由。
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from typing import Literal

import llm_client


logger = logging.getLogger(__name__)


RouteName = Literal["KG_ONLY", "DOC_ONLY", "HYBRID", "OUT_OF_SCOPE"]
VALID_ROUTES = {"KG_ONLY", "DOC_ONLY", "HYBRID", "OUT_OF_SCOPE"}


MEDICAL_KEYWORDS = {
    "病", "疾病", "症状", "病因", "预防", "治疗", "用药", "药", "检查", "诊断",
    "医院", "医生", "科室", "手术", "康复", "护理", "并发症", "治愈", "感染",
    "发烧", "发热", "咳嗽", "头痛", "头疼", "头晕", "胸痛", "腹痛", "胃痛",
    "疼", "痛", "血压", "血糖", "血脂", "高血压", "糖尿病", "冠心病",
    "感冒", "流感", "胃食管反流", "心脏", "肝", "肾", "肺", "胃", "肠",
    "口渴", "多饮", "多尿", "心悸", "恶心", "呕吐", "过敏", "疫苗",
    "处方", "抗生素", "降压", "降糖", "胰岛素", "结节", "肺结节",
    "甲状腺结节", "磨玻璃", "影像", "CT", "胸片", "胸部", "体检",
    "复查", "随访", "肿瘤", "癌", "良性", "恶性",
}


DOCUMENT_KEYWORDS = {
    "文档", "资料", "文件", "上传", "这份", "本文", "上面", "里面", "根据文档",
    "结合文档", "检索", "指南", "报告", "材料", "pdf", "txt", "docx", "xlsx",
    "文章", "这篇文章", "主要讲", "总结", "概括", "摘要", "内容",
}


HYBRID_KEYWORDS = {
    "结合知识图谱", "结合知识库", "同时参考", "综合文档", "综合资料",
    "结合文档和知识图谱", "结合文档和知识库",
}


KG_KEYWORDS = {
    "症状", "病因", "预防", "治疗周期", "治愈概率", "易感人群", "药品",
    "宜吃", "忌吃", "检查项目", "所属科目", "治疗方法", "并发", "生产商",
    "是什么", "有哪些", "怎么办", "吃什么", "做什么检查",
}


OUT_OF_SCOPE_KEYWORDS = {
    "写诗", "诗", "小说", "故事", "代码", "编程", "天气", "股票", "基金",
    "翻译", "旅游", "菜谱", "电影", "游戏", "数学题", "作文", "情书",
}


@dataclass(frozen=True)
class QueryRoute:
    route: RouteName
    is_medical: bool
    use_kg: bool
    use_doc: bool
    reason: str
    confidence: float = 0.75
    router: str = "rule"

    def to_dict(self) -> dict:
        return asdict(self)


def _copy_route(
    route: QueryRoute,
    *,
    reason: str | None = None,
    confidence: float | None = None,
    router: str | None = None,
) -> QueryRoute:
    return QueryRoute(
        route=route.route,
        is_medical=route.is_medical,
        use_kg=route.use_kg,
        use_doc=route.use_doc,
        reason=reason if reason is not None else route.reason,
        confidence=confidence if confidence is not None else route.confidence,
        router=router if router is not None else route.router,
    )


def route_query(query: str, intent_response: str = "", entities: dict | None = None) -> QueryRoute:
    """判断用户问题的范围和知识来源。

    当前是规则版：透明、稳定、便于调试。后续可以把这个函数替换成 LLM router，
    或接入 LangGraph 节点。
    """
    text = (query or "").strip()
    merged = f"{text}\n{intent_response or ''}"
    entities = entities or {}

    has_medical_keyword = any(keyword in merged for keyword in MEDICAL_KEYWORDS)
    has_entity = any(value for value in entities.values())
    has_doc_keyword = any(keyword.lower() in merged.lower() for keyword in DOCUMENT_KEYWORDS)
    has_hybrid_keyword = any(keyword in merged for keyword in HYBRID_KEYWORDS)
    has_kg_keyword = any(keyword in merged for keyword in KG_KEYWORDS)
    has_nonmedical_keyword = any(keyword in merged for keyword in OUT_OF_SCOPE_KEYWORDS)

    if has_nonmedical_keyword and not has_medical_keyword and not has_entity:
        return QueryRoute(
            route="OUT_OF_SCOPE",
            is_medical=False,
            use_kg=False,
            use_doc=False,
            reason="命中非医疗任务关键词",
        )

    if has_doc_keyword and not has_medical_keyword and not has_entity:
        return QueryRoute(
            route="DOC_ONLY",
            is_medical=True,
            use_kg=False,
            use_doc=True,
            reason="问题指向当前对话上传文档，允许先走文档检索",
        )

    if not has_medical_keyword and not has_entity:
        return QueryRoute(
            route="HYBRID",
            is_medical=True,
            use_kg=True,
            use_doc=True,
            reason="未命中医疗关键词或医疗实体，但不属于明显非医疗任务，进入证据检索",
        )

    if has_doc_keyword and has_hybrid_keyword:
        return QueryRoute(
            route="HYBRID",
            is_medical=True,
            use_kg=True,
            use_doc=True,
            reason="问题明确要求综合文档和知识图谱",
        )

    if has_doc_keyword:
        return QueryRoute(
            route="DOC_ONLY",
            is_medical=True,
            use_kg=False,
            use_doc=True,
            reason="问题明确指向上传文档或资料",
        )

    if has_kg_keyword or has_entity:
        return QueryRoute(
            route="KG_ONLY",
            is_medical=True,
            use_kg=True,
            use_doc=False,
            reason="问题适合查询结构化医疗知识图谱",
        )

    return QueryRoute(
        route="HYBRID",
        is_medical=True,
        use_kg=True,
        use_doc=True,
        reason="医疗相关但知识来源不明确，使用混合检索",
    )


def _extract_json_object(text: str) -> dict:
    text = (text or "").strip()
    if not text:
        raise ValueError("empty LLM router response")
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:].strip()
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start < 0 or end <= start:
            raise
        parsed = json.loads(text[start:end + 1])
    if not isinstance(parsed, dict):
        raise ValueError("LLM router response is not a JSON object")
    return parsed


def _bool_field(payload: dict, name: str, default: bool) -> bool:
    value = payload.get(name, default)
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "是", "医疗相关"}
    return bool(value)


def _confidence(value) -> float:
    try:
        score = float(value)
    except (TypeError, ValueError):
        score = 0.6
    return max(0.0, min(1.0, score))


def _route_from_llm_payload(payload: dict, fallback: QueryRoute) -> QueryRoute:
    route = str(payload.get("route", "")).strip().upper()
    if route not in VALID_ROUTES:
        raise ValueError(f"invalid LLM route: {route!r}")
    if route == "OUT_OF_SCOPE":
        is_medical = False
        use_kg = False
        use_doc = False
    else:
        is_medical = _bool_field(payload, "is_medical", True)
        use_kg = _bool_field(payload, "use_kg", route in {"KG_ONLY", "HYBRID"})
        use_doc = _bool_field(payload, "use_doc", route in {"DOC_ONLY", "HYBRID"})
    reason = str(payload.get("reason") or fallback.reason).strip()
    return QueryRoute(
        route=route,  # type: ignore[arg-type]
        is_medical=is_medical,
        use_kg=use_kg,
        use_doc=use_doc,
        reason=reason,
        confidence=_confidence(payload.get("confidence")),
        router="llm",
    )


def _is_high_confidence_rule_route(
    query: str,
    intent_response: str,
    entities: dict,
    route: QueryRoute,
) -> bool:
    merged = f"{query or ''}\n{intent_response or ''}"
    has_doc_keyword = any(keyword.lower() in merged.lower() for keyword in DOCUMENT_KEYWORDS)
    has_hybrid_keyword = any(keyword in merged for keyword in HYBRID_KEYWORDS)
    has_nonmedical_keyword = any(keyword in merged for keyword in OUT_OF_SCOPE_KEYWORDS)
    has_entity = any(value for value in entities.values())
    has_kg_keyword = any(keyword in merged for keyword in KG_KEYWORDS)

    if route.route == "OUT_OF_SCOPE":
        return True
    if has_nonmedical_keyword:
        return False
    if route.route == "HYBRID" and has_doc_keyword and has_hybrid_keyword:
        return True
    if route.route == "DOC_ONLY" and has_doc_keyword and not has_hybrid_keyword:
        return True
    if route.route == "KG_ONLY" and not has_doc_keyword and (has_entity or has_kg_keyword):
        return True
    return False


def _build_llm_router_prompt(
    query: str,
    intent_response: str,
    entities: dict,
    rule_route: QueryRoute,
) -> str:
    return (
        "你是医疗问答系统的路由器。请根据用户问题、NER实体、意图识别结果，"
        "判断问题应该走哪条路线。不要回答用户问题，只输出 JSON。\n\n"
        "可选 route：\n"
        "- KG_ONLY：适合查询疾病症状、病因、检查、药品、治疗方法等结构化医学知识。\n"
        "- DOC_ONLY：适合只依赖用户上传文档、报告、论文、截图内容的问题。\n"
        "- HYBRID：适合需要同时结合上传文档和医学知识图谱的问题。\n"
        "- OUT_OF_SCOPE：非医疗健康相关问题，或医疗主题下的写作、代码、股票、旅游等非问答任务。\n\n"
        "字段要求：\n"
        "{"
        '"route": "KG_ONLY|DOC_ONLY|HYBRID|OUT_OF_SCOPE", '
        '"is_medical": true/false, '
        '"use_kg": true/false, '
        '"use_doc": true/false, '
        '"confidence": 0到1之间的数字, '
        '"reason": "一句中文理由"'
        "}\n\n"
        "注意：如果用户明确要求结合报告/文档和知识库，优先 HYBRID。"
        "如果问题只是总结或询问当前上传材料，优先 DOC_ONLY。"
        "如果是标准疾病知识查询，优先 KG_ONLY。"
        "如果是非医疗任务，即使包含医疗词，也应 OUT_OF_SCOPE。\n\n"
        f"用户问题：{query}\n"
        f"NER实体：{json.dumps(entities, ensure_ascii=False)}\n"
        f"意图识别结果：{intent_response or ''}\n"
        f"规则路由参考：{json.dumps(rule_route.to_dict(), ensure_ascii=False)}\n"
        "请输出 JSON："
    )


def route_query_with_llm(query: str, intent_response: str = "", entities: dict | None = None) -> QueryRoute:
    """规则硬安全门 + LLM 语义路由。

    高置信规则直接返回；低置信、复杂或边界问题交给 LLM Router。
    LLM 调用失败或输出非法时，自动回退到规则路由。
    """
    entities = entities or {}
    rule_route = route_query(query, intent_response, entities)
    if _is_high_confidence_rule_route(query, intent_response, entities, rule_route):
        return _copy_route(rule_route, confidence=0.95, router="rule_high_confidence")

    prompt = _build_llm_router_prompt(query, intent_response, entities, rule_route)
    try:
        response = llm_client.generate(prompt)
        payload = _extract_json_object(response)
        llm_route = _route_from_llm_payload(payload, rule_route)
        if llm_route.confidence < 0.35:
            return _copy_route(
                rule_route,
                reason=f"{rule_route.reason}；LLM路由置信度过低，回退规则结果",
                confidence=rule_route.confidence,
                router="rule_fallback_low_confidence",
            )
        return llm_route
    except Exception as exc:
        logger.warning("LLM router failed, falling back to rule route: %s", exc)
        return _copy_route(
            rule_route,
            reason=f"{rule_route.reason}；LLM路由失败，已回退规则结果",
            confidence=rule_route.confidence,
            router="rule_fallback",
        )
