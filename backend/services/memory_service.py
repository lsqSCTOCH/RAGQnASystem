"""Short-term and long-term conversation memory helpers."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import llm_client


logger = logging.getLogger(__name__)

RECENT_CONTEXT_LIMIT_CHARS = 1800
PERSISTENT_NOTE_LIMIT_CHARS = 600


@dataclass(frozen=True)
class MemoryContext:
    recent_context: str
    persistent_note: str
    standalone_question: str
    rewrite_used: bool

    def to_debug(self) -> dict:
        return {
            "recent_context": self.recent_context,
            "persistent_note": self.persistent_note,
            "standalone_question": self.standalone_question,
            "rewrite_used": self.rewrite_used,
        }


def _compact(text: str, limit: int) -> str:
    text = (text or "").strip()
    if len(text) <= limit:
        return text
    return f"{text[:limit].rstrip()}..."


def build_recent_context(messages: list[dict], max_messages: int = 6) -> str:
    """Format recent raw chat messages as short-term memory."""
    if not messages:
        return ""
    selected = messages[-max_messages:]
    lines: list[str] = []
    for item in selected:
        role = item.get("role", "")
        if role == "user":
            label = "用户"
        elif role == "assistant":
            label = "助手"
        else:
            label = role or "消息"
        content = " ".join((item.get("content") or "").split())
        if not content:
            continue
        lines.append(f"{label}：{content}")
    return _compact("\n".join(lines), RECENT_CONTEXT_LIMIT_CHARS)


def rewrite_standalone_question(
    *,
    current_question: str,
    recent_context: str,
    persistent_note: str,
) -> tuple[str, bool]:
    """Rewrite a follow-up into a standalone medical question."""
    if not recent_context.strip() and not persistent_note.strip():
        return current_question, False

    prompt = (
        "请根据长期记忆和最近对话，将当前用户问题改写成一个独立、完整的医疗问答问题。"
        "如果当前问题本身已经完整，原样返回。不要回答问题，只输出改写后的问题。\n\n"
        f"长期记忆：\n{persistent_note or '无'}\n\n"
        f"最近对话：\n{recent_context or '无'}\n\n"
        f"当前问题：\n{current_question}\n\n"
        "改写后的独立问题："
    )
    try:
        rewritten = llm_client.generate(prompt).strip().strip('"').strip()
    except Exception:
        logger.exception("Standalone question rewrite failed")
        return current_question, False
    if not rewritten:
        return current_question, False
    return rewritten, rewritten != current_question


def build_memory_prompt_context(memory: MemoryContext, original_question: str) -> str:
    """Build prompt prefix. Memory helps context resolution but cannot override evidence."""
    if not memory.recent_context and not memory.persistent_note and not memory.rewrite_used:
        return ""
    parts = [
        "<记忆使用规则>以下长期记忆和最近对话只用于理解用户当前问题的上下文，"
        "不能替代知识图谱或文档证据。最终回答必须优先依据本轮检索到的证据；"
        "如果记忆与证据冲突，以证据为准。</记忆使用规则>"
    ]
    if memory.persistent_note:
        parts.append(f"<长期记忆>{memory.persistent_note}</长期记忆>")
    if memory.recent_context:
        parts.append(f"<最近对话>{memory.recent_context}</最近对话>")
    if memory.rewrite_used:
        parts.append(
            f"<原始问题>{original_question}</原始问题>"
            f"<改写后的独立问题>{memory.standalone_question}</改写后的独立问题>"
        )
    return "".join(parts)


def update_persistent_note(
    *,
    old_note: str,
    user_message: str,
    assistant_answer: str,
) -> str:
    """Update long-term session memory after one turn."""
    if not user_message.strip() or not assistant_answer.strip():
        return old_note
    prompt = (
        "你是医疗问答系统的会话记忆管理器。请根据现有长期记忆和最新一轮对话，"
        "更新一段简洁记忆，只保留对后续医疗问答有帮助的信息，例如用户关注的疾病、"
        "症状、报告异常项、用药问题、已上传材料类型。不要保存无关闲聊，不要保存完整隐私原文。"
        "控制在300字以内。只输出更新后的记忆文本。\n\n"
        f"现有长期记忆：\n{old_note or '无'}\n\n"
        f"最新一轮对话：\n用户：{user_message}\n助手：{assistant_answer}\n\n"
        "更新后的长期记忆："
    )
    try:
        note = llm_client.generate(prompt).strip()
    except Exception:
        logger.exception("Persistent note update failed")
        return old_note
    return _compact(note, PERSISTENT_NOTE_LIMIT_CHARS) if note else old_note


def build_memory_context(
    *,
    current_question: str,
    recent_messages: list[dict],
    persistent_note: str,
) -> MemoryContext:
    recent_context = build_recent_context(recent_messages)
    standalone_question, rewrite_used = rewrite_standalone_question(
        current_question=current_question,
        recent_context=recent_context,
        persistent_note=persistent_note,
    )
    return MemoryContext(
        recent_context=recent_context,
        persistent_note=persistent_note,
        standalone_question=standalone_question,
        rewrite_used=rewrite_used,
    )
