"""Per-turn context for LangChain tools.

The current QA pipeline does not use agents yet. This module mirrors the
lightweight trace handoff pattern from SuperMew while using ContextVar so
FastAPI requests do not share state accidentally.
"""

from __future__ import annotations

from contextvars import ContextVar
from copy import deepcopy
from typing import Any


_TOOL_CONTEXT: ContextVar[dict[str, Any] | None] = ContextVar(
    "ragqna_tool_context",
    default=None,
)


def reset_tool_context() -> None:
    """Reset tool traces for one logical turn."""
    _TOOL_CONTEXT.set({
        "tool_calls": [],
        "tool_outputs": [],
        "rag_trace": None,
    })


def _ensure_context() -> dict[str, Any]:
    context = _TOOL_CONTEXT.get()
    if context is None:
        context = {
            "tool_calls": [],
            "tool_outputs": [],
            "rag_trace": None,
        }
        _TOOL_CONTEXT.set(context)
    return context


def record_tool_call(name: str, arguments: dict[str, Any], output: Any) -> None:
    """Record a tool invocation and its output for admin/debug views."""
    context = _ensure_context()
    context["tool_calls"].append({
        "name": name,
        "arguments": deepcopy(arguments),
    })
    context["tool_outputs"].append({
        "name": name,
        "output": deepcopy(output),
    })


def record_rag_trace(rag_trace: dict[str, Any] | None) -> None:
    """Store the latest RAG trace produced by a document-search tool."""
    if not rag_trace:
        return
    context = _ensure_context()
    context["rag_trace"] = deepcopy(rag_trace)


def get_tool_context(clear: bool = True) -> dict[str, Any]:
    """Return recorded tool traces, optionally clearing them afterwards."""
    context = deepcopy(_TOOL_CONTEXT.get() or {
        "tool_calls": [],
        "tool_outputs": [],
        "rag_trace": None,
    })
    if clear:
        reset_tool_context()
    return context
