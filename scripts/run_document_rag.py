"""运行 SuperMew 风格轻量文档 RAG pipeline。

用法：

    python scripts/run_document_rag.py "糖尿病有什么症状"
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rag.pipeline import run_document_rag


def main() -> None:
    parser = argparse.ArgumentParser(description="运行文档 RAG pipeline")
    parser.add_argument("query", help="用户问题")
    parser.add_argument("--top-k", type=int, default=3, help="最终返回文档片段数量")
    args = parser.parse_args()

    result = run_document_rag(args.query, top_k=args.top_k)
    docs = result.get("docs", [])
    trace = result.get("rag_trace", {})

    print("RAG trace:")
    print(json.dumps(trace, ensure_ascii=False, indent=2, default=str))

    if not docs:
        print("\nNo relevant chunks found.")
        return

    print("\nFinal docs:")
    for idx, item in enumerate(docs, 1):
        merge_note = ""
        if item.get("auto_merged"):
            merge_note = f" auto-merged={item.get('merge_level', '')}"
        print(
            f"\n[{idx}] {item.get('filename', '')} "
            f"page={item.get('page_number', 0)} "
            f"level=L{item.get('chunk_level', 0)} "
            f"score={item.get('score', 0):.4f}"
            f"{merge_note}"
        )
        print(item.get("text", "")[:1000])


if __name__ == "__main__":
    main()
