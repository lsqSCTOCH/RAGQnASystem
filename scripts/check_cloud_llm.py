"""Check the OpenAI-compatible cloud LLM configuration and response shape.

Usage:
    .venv/bin/python scripts/check_cloud_llm.py
    .venv/bin/python scripts/check_cloud_llm.py --models
    .venv/bin/python scripts/check_cloud_llm.py --stream
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from urllib import error, request


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import settings  # noqa: E402
from llm_client import _extract_json_text  # noqa: E402


def _mask_key(value: str) -> str:
    if not value:
        return "<empty>"
    if len(value) <= 10:
        return value[:2] + "***"
    return value[:6] + "***" + value[-4:]


def _preview(text: str, limit: int = 1800) -> str:
    text = text or ""
    if len(text) <= limit:
        return text
    return text[:limit] + "...<truncated>"


def _chat_url() -> str:
    return settings.CLOUD_LLM_BASE_URL.rstrip("/") + "/chat/completions"


def _models_url() -> str:
    return settings.CLOUD_LLM_BASE_URL.rstrip("/") + "/models"


def _request_json(url: str, *, payload: dict | None = None, accept: str = "application/json"):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = request.Request(
        url,
        data=data,
        headers={
            "Authorization": f"Bearer {settings.CLOUD_LLM_API_KEY}",
            "Content-Type": "application/json",
            "Accept": accept,
        },
        method="POST" if payload is not None else "GET",
    )
    try:
        response = request.urlopen(req, timeout=settings.CLOUD_LLM_TIMEOUT)
        body = response.read().decode(response.headers.get_content_charset() or "utf-8", errors="replace")
        return response.status, response.headers.get("Content-Type", ""), body
    except error.HTTPError as exc:
        body = exc.read().decode(exc.headers.get_content_charset() or "utf-8", errors="replace")
        return exc.code, exc.headers.get("Content-Type", ""), body


def show_config(model: str) -> None:
    print("Cloud LLM config")
    print(f"  base_url: {settings.CLOUD_LLM_BASE_URL}")
    print(f"  model: {model}")
    print(f"  api_key: {_mask_key(settings.CLOUD_LLM_API_KEY)}")
    print(f"  timeout: {settings.CLOUD_LLM_TIMEOUT}")
    print(f"  max_retries: {settings.CLOUD_LLM_MAX_RETRIES}")
    print(f"  max_tokens: {settings.CLOUD_LLM_MAX_TOKENS}")
    print(f"  temperature: {settings.CLOUD_LLM_TEMPERATURE}")
    print(f"  cloud_stream: {settings.CLOUD_LLM_STREAM}")


def check_models() -> None:
    status, content_type, body = _request_json(_models_url())
    print(f"\nGET /models -> status={status}, content_type={content_type}")
    try:
        data = json.loads(body)
    except json.JSONDecodeError:
        print(_preview(body))
        return
    models = data.get("data") or data.get("models") or []
    if not models:
        print(json.dumps(data, ensure_ascii=False, indent=2)[:3000])
        return
    print("Models:")
    for item in models[:80]:
        if isinstance(item, str):
            print(f"  - {item}")
        elif isinstance(item, dict):
            print(f"  - {item.get('id') or item.get('name') or item}")


def check_chat(prompt: str, *, model: str, stream: bool, raw: bool) -> None:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": stream,
        "temperature": settings.CLOUD_LLM_TEMPERATURE,
        "max_tokens": min(settings.CLOUD_LLM_MAX_TOKENS, 256),
    }
    status, content_type, body = _request_json(
        _chat_url(),
        payload=payload,
        accept="text/event-stream" if stream else "application/json",
    )
    print(f"\nPOST /chat/completions -> status={status}, content_type={content_type}")
    if raw:
        print("Raw body preview:")
        print(_preview(body))

    if "text/event-stream" in content_type or body.lstrip().startswith("data:"):
        chunks: list[str] = []
        events = 0
        last_payload = ""
        for line in body.splitlines():
            line = line.strip()
            if not line.startswith("data:"):
                continue
            data = line[len("data:"):].strip()
            if data == "[DONE]":
                break
            events += 1
            last_payload = data
            try:
                chunk = json.loads(data)
            except json.JSONDecodeError:
                continue
            for choice in chunk.get("choices") or []:
                delta = choice.get("delta") or {}
                message = choice.get("message") or {}
                text = delta.get("content") or message.get("content") or choice.get("text") or ""
                if text:
                    chunks.append(text)
        text = "".join(chunks)
        print(f"SSE events: {events}")
        print(f"Text length: {len(text)}")
        if text:
            print("Text:")
            print(text)
        else:
            print("No text content in SSE.")
            print("Last payload:")
            print(_preview(last_payload))
        return

    try:
        data = json.loads(body)
    except json.JSONDecodeError:
        print("Non-JSON response:")
        print(_preview(body))
        return

    text = _extract_json_text(data)
    print(f"Text length: {len(text)}")
    if text:
        print("Text:")
        print(text)
    else:
        print("JSON response has no text content:")
        print(json.dumps(data, ensure_ascii=False, indent=2)[:3000])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", action="store_true", help="also request /models")
    parser.add_argument("--model", default=settings.CLOUD_LLM_MODEL, help="temporarily test another model name")
    parser.add_argument(
        "--stream",
        action="store_true",
        default=settings.CLOUD_LLM_STREAM,
        help="test chat/completions with stream=true; default follows CLOUD_LLM_STREAM",
    )
    parser.add_argument("--no-stream", action="store_false", dest="stream", help="force stream=false")
    parser.add_argument("--raw", action="store_true", help="show raw response body preview")
    parser.add_argument("--prompt", default="请用一句中文回复：云端模型连接正常。")
    args = parser.parse_args()

    show_config(args.model)
    if not settings.CLOUD_LLM_BASE_URL or not settings.CLOUD_LLM_API_KEY or not settings.CLOUD_LLM_MODEL:
        print("\nCloud LLM is not fully configured.")
        return
    if args.models:
        check_models()
    check_chat(args.prompt, model=args.model, stream=args.stream, raw=args.raw)


if __name__ == "__main__":
    main()
