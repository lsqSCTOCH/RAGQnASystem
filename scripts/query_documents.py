"""查询文档 RAG 库中的相关片段。

用法：

    python scripts/query_documents.py "这份文档讲了什么"
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rag.retriever import DocumentRetriever


def main() -> None:
    parser = argparse.ArgumentParser(description="从文档 RAG 库检索相关片段")
    parser.add_argument("query", help="查询问题")
    parser.add_argument("--top-k", type=int, default=5, help="返回片段数量")
    args = parser.parse_args()

    results = DocumentRetriever().retrieve(args.query, top_k=args.top_k)
    if not results:
        print("No relevant chunks found.")
        return

    for idx, item in enumerate(results, 1):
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
