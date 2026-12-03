"""结构化输出：JSON 提取 → pydantic 校验 → 失败重试 1 次。

口径（`ai/02` §6）：

- 模型输出非 JSON 或 schema 不合格 → **内部重试 1 次**（把校验错误回灌给模型纠偏）；
- 仍失败 → 抛 `StructuredOutputError`，对外是 `50000` + `data.raw`；
- **绝不返回「看起来正常但缺字段」的 JSON** —— 宁可报错，让业务服显式处理。

为什么不直接用 `response_format={"type": "json_object"}`：
它只保证"是 JSON"，不保证字段齐全；而我们要的是后者，所以校验与纠偏这一层不能省。
（对支持的供应商仍然会带上 response_format 作为第一道保险，见 `build_llm` 的调用方。）
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from typing import Any, TypeVar

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from pydantic import BaseModel, ValidationError

from app.core.envelope import ErrorCode
from app.core.errors import AIServiceError
from app.core.logger import get_logger
from app.llm.invoke import extract_usage, reasoning_of, text_of
from app.schemas.news import TokenUsage

_log = get_logger()

SchemaT = TypeVar("SchemaT", bound=BaseModel)

# ```json ... ``` 包裹是模型最常见的"多此一举"
_FENCE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$", re.IGNORECASE)

# 回灌给模型的纠偏提示：只说"哪里不合规"，不重复原始指令（省 token）
_CORRECTION = (
    "上一条输出不是合法 JSON 或不符合约定结构。请只输出**一个 JSON 对象**，"
    "不要 Markdown 代码块、不要解释文字、不要注释。校验错误：{error}"
)


class StructuredOutputError(AIServiceError):
    """模型反复给出不可用结构：对外 50000，附带 raw 供人工看（`ai/02` §6）。"""

    code = ErrorCode.INTERNAL

    def __init__(self, message: str, raw: str) -> None:
        super().__init__(message)
        self.raw = raw[:4000]


def parse_json_object(text: str) -> dict[str, Any]:
    """从模型输出里抠出 JSON 对象；容忍 ```json 包裹与前后解释文字。"""
    raw = _FENCE.sub("", text or "").strip()
    if not raw:
        raise ValueError("模型返回为空")

    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        # 前后夹了说明文字：取第一个 { 到最后一个 }
        start, end = raw.find("{"), raw.rfind("}")
        if start < 0 or end <= start:
            raise ValueError("模型返回中找不到 JSON 对象") from None
        parsed = json.loads(raw[start : end + 1])

    if not isinstance(parsed, dict):
        raise ValueError("模型返回的不是 JSON 对象")
    return parsed


async def generate_json(
    llm: Any,
    messages: Sequence[BaseMessage],
    schema: type[SchemaT],
    *,
    scene: str,
    max_retries: int = 1,
    capture: dict[str, Any] | None = None,
) -> tuple[SchemaT, TokenUsage, str]:
    """调一次模型并把输出校验成 `schema`。

    返回 (校验后的对象, token 用量, 模型原始文本)。

    `capture` 是旁路出参：思考模式的推理过程不进 JSON、也不该混进返回值，
    传一个 dict 进来就把 `reasoning` 塞进去。只有需要展示思考过程的调用方才传。
    """
    working: list[BaseMessage] = list(messages)
    usage = TokenUsage()
    last_text = ""
    last_error = "未知错误"

    for attempt in range(max_retries + 1):
        message = await llm.ainvoke(working)
        last_text = text_of(message)
        attempt_usage = extract_usage(message)
        if attempt_usage.total:
            usage = attempt_usage
        if capture is not None:
            # 优先取独立字段；取不到就退到「JSON 前缀」这种拼在一起的形态
            reasoning = reasoning_of(message) or prefix_before_json(last_text)
            if reasoning:
                capture["reasoning"] = reasoning

        try:
            data = parse_json_object(last_text)
            return schema.model_validate(data), usage, last_text
        except (ValueError, ValidationError) as exc:
            last_error = _short_error(exc)
            _log.warning(
                "structured.invalid_output",
                scene=scene,
                attempt=attempt + 1,
                error=last_error,
            )
            if attempt >= max_retries:
                break
            working = [
                *working,
                AIMessage(content=last_text[:2000]),
                HumanMessage(content=_CORRECTION.format(error=last_error)),
            ]

    raise StructuredOutputError(f"模型输出不符合约定结构（{scene}）：{last_error}", last_text)


def prefix_before_json(text: str) -> str:
    """把「推理直接拼在 JSON 前面」的那种输出的推理段捞出来。

    有的上游不返回独立的 `reasoning_content`，而是把思考过程当成正文，
    紧跟着才是 JSON（`parse_json_object` 靠首尾大括号兜底，所以能解析成功）。
    这种就得从第一个 `{` 往前切。
    """
    raw = _FENCE.sub("", text or "").strip()
    start = raw.find("{")
    if start <= 0:
        return ""
    prefix = raw[:start].strip()
    # 围栏标记不算推理
    if prefix.lower() in {"json", "```json"}:
        return ""
    return prefix


def _short_error(exc: Exception) -> str:
    """把 pydantic 的校验错误压成一行，避免纠偏提示本身吃掉太多 token。"""
    if isinstance(exc, ValidationError):
        parts: list[str] = []
        for item in exc.errors()[:5]:
            loc = ".".join(str(p) for p in item.get("loc", ()))
            parts.append(f"{loc or 'root'}: {item.get('msg', '')}")
        return "; ".join(parts)
    return str(exc)[:300]
