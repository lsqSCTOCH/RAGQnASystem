"""索引单个文档到 PostgreSQL + Milvus。

用法：

    python scripts/index_document.py path/to/file.pdf
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rag.indexer import DocumentIndexer


def main() -> None:
    parser = argparse.ArgumentParser(description="索引单个文档到文档 RAG 库")
    parser.add_argument("file_path", help="待索引的文档路径")
    args = parser.parse_args()

    file_path = Path(args.file_path)
    if not file_path.is_file():
        raise FileNotFoundError(f"文档不存在: {file_path}")

    result = DocumentIndexer().index_file(str(file_path), file_path.name)
    print("Document indexed successfully:")
    for key, value in result.items():
        print(f"- {key}: {value}")


if __name__ == "__main__":
    main()
