"""调试 Query Router。

用法：

    python scripts/route_query.py "帮我写一首诗"
    python scripts/route_query.py "这份文档里糖尿病的管理重点是什么"
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from query_router import route_query, route_query_with_llm


def main() -> None:
    parser = argparse.ArgumentParser(description="调试问题路由")
    parser.add_argument("query", help="用户问题")
    parser.add_argument("--llm", action="store_true", help="使用规则+LLM混合路由")
    args = parser.parse_args()

    route = route_query_with_llm(args.query) if args.llm else route_query(args.query)
    print(json.dumps(route.to_dict(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
