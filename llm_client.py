"""LLM 调用封装：云端 OpenAI-compatible 优先，失败后降级到 Ollama。

本模块把 ``webui.py`` 从具体 LLM Provider 中解耦出来：

* 云端接口配置完整时，优先调用 OpenAI-compatible ``/chat/completions``；
* 云端调用失败会按配置重试；
* 重试仍失败或云端配置缺失时，自动使用本地 Ollama fallback 模型。
"""

from __future__ import annotations

import json
import logging
import time
from typing import Dict, Iterator, List
from urllib import error, request

import ollama

from config import settings

logger = logging.getLogger(__name__)


Message = Dict[str, str]
MAX_ERROR_BODY_CHARS = 500
DEFAULT_CLOUD_MAX_TOKENS = 1024
DEFAULT_CLOUD_TEMPERATURE = 0.2


def _cloud_enabled() -> bool:
    """云端 LLM 配置完整时返回 True。"""
    return bool(
        settings.CLOUD_LLM_BASE_URL
        and settings.CLOUD_LLM_API_KEY
        and settings.CLOUD_LLM_MODEL
    )


def _chat_completions_url() -> str:
    """拼接 OpenAI-compatible chat completions URL。"""
    return settings.CLOUD_LLM_BASE_URL.rstrip("/") + "/chat/completions"


def _preview_text(text: str, limit: int = MAX_ERROR_BODY_CHARS) -> str:
    """压缩响应体，避免日志被 HTML 错误页刷屏。"""
    text = " ".join((text or "").split())
    if len(text) <= limit:
        return text
    return f"{text[:limit]}..."


def _read_response_text(response) -> str:
    raw = response.read()
    charset = response.headers.get_content_charset() or "utf-8"
    return raw.decode(charset, errors="replace")


def _response_context(response, body: str = "") -> str:
    status = getattr(response, "status", "")
    content_type = response.headers.get("Content-Type", "")
    preview = _preview_text(body)
    return f"status={status}, content_type={content_type}, body_preview={preview!r}"


def _parse_cloud_json_response(response) -> dict:
    body = _read_response_text(response)
    if not body.strip():
        raise RuntimeError(f"cloud LLM returned empty response: {_response_context(response, body)}")
    try:
        return json.loads(body)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"cloud LLM returned non-JSON response: {_response_context(response, body)}") from exc


def _extract_choice_content(choice: dict) -> str:
    """兼容不同 OpenAI-compatible 服务商的 chunk/content 字段。"""
    delta = choice.get("delta") or {}
    message = choice.get("message") or {}
    content = (
        delta.get("content")
        or delta.get("reasoning_content")
        or message.get("content")
        or message.get("reasoning_content")
        or choice.get("text")
        or ""
    )
    return _normalize_content(content)


def _normalize_content(content) -> str:
    """把字符串或 OpenAI 多模态 content parts 统一成文本。"""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                text = item.get("text") or item.get("content") or ""
                if isinstance(text, str):
                    parts.append(text)
        return "".join(parts)
    return ""


def _extract_json_text(data: dict) -> str:
    """兼容 chat/completions 与部分 responses-like JSON 返回。"""
    choices = data.get("choices") or []
    if choices:
        return _extract_choice_content(choices[0])

    output_text = data.get("output_text")
    if isinstance(output_text, str):
        return output_text

    message = data.get("message") or {}
    if isinstance(message, dict):
        text = _normalize_content(message.get("content"))
        if text:
            return text

    output = data.get("output") or []
    if isinstance(output, list):
        parts: list[str] = []
        for item in output:
            if not isinstance(item, dict):
                continue
            parts.append(_normalize_content(item.get("content")))
            for content_item in item.get("content") or []:
                if isinstance(content_item, dict):
                    parts.append(_normalize_content(content_item.get("text") or content_item.get("content")))
        text = "".join(parts)
        if text:
            return text

    return ""


def _collect_cloud_sse_text(response) -> str:
    """把服务商误返回的 SSE 内容收集成普通文本，并保留可诊断错误。"""
    chunks: list[str] = []
    seen_events = 0
    last_payload = ""
    usage = None
    finish_reasons: list[str] = []
    try:
        for raw_line in response:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("data:"):
                continue
            data = line[len("data:"):].strip()
            if data == "[DONE]":
                break
            seen_events += 1
            last_payload = data
            chunk = json.loads(data)
            if "error" in chunk:
                raise RuntimeError(chunk["error"])
            if chunk.get("usage"):
                usage = chunk.get("usage")
            for choice in chunk.get("choices") or []:
                if choice.get("finish_reason"):
                    finish_reasons.append(str(choice.get("finish_reason")))
                content = _extract_choice_content(choice)
                if content:
                    chunks.append(content)
    finally:
        response.close()

    text = "".join(chunks)
    if text:
        return text
    raise RuntimeError(
        "cloud LLM returned SSE response without text content: "
        f"events={seen_events}, finish_reasons={finish_reasons}, "
        f"usage={usage}, last_payload={_preview_text(last_payload)!r}"
    )


def _cloud_chat_once(messages: List[Message], stream: bool) -> str | Iterator[str]:
    """调用一次云端 OpenAI-compatible chat completions 接口。"""
    payload = {
        "model": settings.CLOUD_LLM_MODEL,
        "messages": messages,
        "stream": stream,
        "temperature": settings.CLOUD_LLM_TEMPERATURE,
        "max_tokens": settings.CLOUD_LLM_MAX_TOKENS,
    }
    body = json.dumps(payload).encode("utf-8")
    req = request.Request(
        _chat_completions_url(),
        data=body,
        headers={
            "Authorization": f"Bearer {settings.CLOUD_LLM_API_KEY}",
            "Content-Type": "application/json",
            "Accept": "text/event-stream" if stream else "application/json",
        },
        method="POST",
    )

    try:
        response = request.urlopen(req, timeout=settings.CLOUD_LLM_TIMEOUT)
    except error.HTTPError as exc:
        body = exc.read().decode(exc.headers.get_content_charset() or "utf-8", errors="replace")
        raise RuntimeError(f"cloud LLM HTTP error: {_response_context(exc, body)}") from exc
    if not stream:
        content_type = response.headers.get("Content-Type", "")
        if "text/event-stream" in content_type:
            return _collect_cloud_sse_text(response)
        data = _parse_cloud_json_response(response)
        text = _extract_json_text(data)
        if not text:
            raise RuntimeError(
                "cloud LLM response has no text content: "
                f"{_response_context(response, json.dumps(data, ensure_ascii=False))}"
            )
        return text

    return _iter_cloud_sse(response)


def _iter_cloud_sse(response) -> Iterator[str]:
    """解析 OpenAI-compatible SSE 流，逐段产出文本。"""
    try:
        for raw_line in response:
            line = raw_line.decode("utf-8").strip()
            if not line or not line.startswith("data:"):
                continue
            data = line[len("data:"):].strip()
            if data == "[DONE]":
                break
            chunk = json.loads(data)
            if "error" in chunk:
                raise RuntimeError(chunk["error"])
            choices = chunk.get("choices") or []
            if not choices:
                continue
            content = _extract_choice_content(choices[0])
            if content:
                yield content
    finally:
        response.close()


def _cloud_generate_with_retry(messages: List[Message]) -> str:
    """云端非流式生成，失败按配置重试。"""
    last_error: Exception | None = None
    for attempt in range(1, settings.CLOUD_LLM_MAX_RETRIES + 1):
        try:
            logger.info(
                "Using cloud LLM for generate: model=%s, attempt=%d/%d",
                settings.CLOUD_LLM_MODEL,
                attempt,
                settings.CLOUD_LLM_MAX_RETRIES,
            )
            result = _cloud_chat_once(messages, stream=settings.CLOUD_LLM_STREAM)
            if isinstance(result, str):
                text = result
            else:
                text = "".join(result)
            if text:
                logger.info("Cloud LLM generate succeeded: model=%s", settings.CLOUD_LLM_MODEL)
                return text
            raise RuntimeError("cloud LLM returned empty response")
        except (error.URLError, TimeoutError, KeyError, ValueError, RuntimeError) as exc:
            last_error = exc
            logger.warning(
                "Cloud LLM generate failed (%d/%d): %s",
                attempt,
                settings.CLOUD_LLM_MAX_RETRIES,
                exc,
            )
            if attempt < settings.CLOUD_LLM_MAX_RETRIES:
                time.sleep(settings.CLOUD_LLM_RETRY_BACKOFF * attempt)
    raise RuntimeError("cloud LLM generate failed after retries") from last_error


def _cloud_stream_with_retry(messages: List[Message]) -> Iterator[str]:
    """云端流式生成；建立流失败会重试，流中途失败交给上层 fallback。"""
    last_error: Exception | None = None
    for attempt in range(1, settings.CLOUD_LLM_MAX_RETRIES + 1):
        try:
            result = _cloud_chat_once(messages, stream=True)
            assert not isinstance(result, str)
            yield from result
            return
        except (error.URLError, TimeoutError, KeyError, ValueError, RuntimeError) as exc:
            last_error = exc
            logger.warning(
                "Cloud LLM stream failed (%d/%d): %s",
                attempt,
                settings.CLOUD_LLM_MAX_RETRIES,
                exc,
            )
            if attempt < settings.CLOUD_LLM_MAX_RETRIES:
                time.sleep(settings.CLOUD_LLM_RETRY_BACKOFF * attempt)
    raise RuntimeError("cloud LLM stream failed after retries") from last_error


def generate(prompt: str) -> str:
    """生成一段完整文本；云端失败后返回 Ollama fallback 结果。"""
    messages = [{"role": "user", "content": prompt}]
    if _cloud_enabled():
        try:
            return _cloud_generate_with_retry(messages)
        except RuntimeError as exc:
            logger.warning(
                "Cloud LLM unavailable, falling back to Ollama model %s: %s",
                settings.OLLAMA_FALLBACK_MODEL,
                exc,
            )
    else:
        logger.info("Cloud LLM is not configured, using Ollama fallback")

    logger.info("Using Ollama fallback for generate: model=%s", settings.OLLAMA_FALLBACK_MODEL)
    return ollama.generate(model=settings.OLLAMA_FALLBACK_MODEL, prompt=prompt)["response"]


def chat_stream(prompt: str) -> Iterator[str]:
    """流式生成文本；云端失败后流式降级到 Ollama fallback。"""
    messages = [{"role": "user", "content": prompt}]
    if _cloud_enabled():
        try:
            if settings.CLOUD_LLM_STREAM:
                logger.info("Using cloud LLM for stream: model=%s", settings.CLOUD_LLM_MODEL)
                yield from _cloud_stream_with_retry(messages)
                logger.info("Cloud LLM stream completed: model=%s", settings.CLOUD_LLM_MODEL)
            else:
                logger.info("Using cloud LLM non-stream mode for chat_stream: model=%s", settings.CLOUD_LLM_MODEL)
                yield _cloud_generate_with_retry(messages)
            return
        except RuntimeError as exc:
            logger.warning(
                "Cloud LLM stream unavailable, falling back to Ollama model %s: %s",
                settings.OLLAMA_FALLBACK_MODEL,
                exc,
            )
    else:
        logger.info("Cloud LLM is not configured, using Ollama fallback")

    logger.info("Using Ollama fallback for stream: model=%s", settings.OLLAMA_FALLBACK_MODEL)
    for chunk in ollama.chat(
        model=settings.OLLAMA_FALLBACK_MODEL,
        messages=messages,
        stream=True,
    ):
        content = chunk.get("message", {}).get("content")
        if content:
            yield content
