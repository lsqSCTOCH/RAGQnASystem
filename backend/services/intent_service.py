"""Intent recognition service reused by the FastAPI chat endpoint."""

from __future__ import annotations

import logging

import llm_client


logger = logging.getLogger(__name__)


INTENT_CATEGORIES = [
    "查询疾病简介",
    "查询疾病病因",
    "查询疾病预防措施",
    "查询疾病治疗周期",
    "查询治愈概率",
    "查询疾病易感人群",
    "查询疾病所需药品",
    "查询疾病宜吃食物",
    "查询疾病忌吃食物",
    "查询疾病所需检查项目",
    "查询疾病所属科目",
    "查询疾病的症状",
    "查询疾病的治疗方法",
    "查询疾病的并发疾病",
    "查询药品的生产商",
]


def recognize_intent(query: str) -> str:
    """Use the configured LLM to recognize medical KG query intents."""
    categories = "\n".join(f'- "{item}"' for item in INTENT_CATEGORIES)
    prompt = f"""
阅读下列提示，回答问题（问题在输入的最后）:
当你试图识别用户问题中的查询意图时，你需要仔细分析问题，并在预定义的查询类别中一一进行判断。
如果用户问题明确或隐含地包含了某个类别的查询意图，请将该类别添加到输出列表中。

**查询类别**
{categories}

**输出要求**
- 你的所有输出都必须来自上述查询类别，不可创造新的类别。
- 输出类别数量不要超过 5 个。
- 如果用户询问某个疾病，一般优先包含“查询疾病简介”。
- 输出格式为 Python 列表，后面可以用 # 简短解释原因。

**示例**
输入："感冒了，怎么办才好？"
输出：["查询疾病简介","查询疾病所需药品","查询疾病的治疗方法"] # 用户想了解感冒和处理方法

输入："癌症会引发其他疾病吗？"
输出：["查询疾病简介","查询疾病的并发疾病"] # 用户询问疾病并发关系

现在请判断下面这个问题：
问题输入："{query}"
输出：
"""
    result = llm_client.generate(prompt)
    logger.debug("Intent recognition result: %s", result)
    return result
