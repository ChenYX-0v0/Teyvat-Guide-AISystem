"""LangChain 消息适配层：取文本 / token 用量 / 结束原因。

四个任务站共用这一处，任何 langchain / 上游版本差异都收在这里，
业务代码不要自己 `getattr(message, ...)`。
"""

from __future__ import annotations

from typing import Any

from langchain_core.messages import AIMessage

from app.schemas.news import TokenUsage


def text_of(message: Any) -> str:
    """规范化消息内容（multimodal 时 content 可能是部件数组）。"""
    content = getattr(message, "content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, dict):
                parts.append(str(part.get("text", "")))
            else:
                parts.append(str(part))
        return "".join(parts)
    return str(content or "")


def reasoning_of(message: Any) -> str:
    """取思考模式的推理文本。

    各家摆放位置不一致：DeepSeek 与千问兼容模式多放在 `additional_kwargs`
    的 `reasoning_content`，也有上游塞进 `response_metadata`。两处都找一遍，
    都没有就返回空串——**没有思考内容不是错误**，调用方按「无」处理即可。
    """
    for holder in (
        getattr(message, "additional_kwargs", None),
        getattr(message, "response_metadata", None),
    ):
        if not isinstance(holder, dict):
            continue
        for key in ("reasoning_content", "reasoning"):
            value = holder.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
    return ""


def extract_usage(message: Any) -> TokenUsage:
    """从消息里提取 token 用量，兼容原始 usage 与 usage_metadata 两种形态。

    `cached` 单独统计的原因：命中的前缀缓存单价约为未命中的 1/50（`ai/05` §4），
    混进 input 里会让成本核算完全失真。
    """
    raw = (getattr(message, "response_metadata", None) or {}).get("token_usage") or {}
    meta = getattr(message, "usage_metadata", None) or {}

    input_tokens = raw.get("prompt_tokens") or meta.get("input_tokens") or 0
    output_tokens = raw.get("completion_tokens") or meta.get("output_tokens") or 0
    total = raw.get("total_tokens") or meta.get("total_tokens") or (input_tokens + output_tokens)

    cached = (
        raw.get("prompt_cache_hit_tokens")
        or (raw.get("prompt_tokens_details") or {}).get("cached_tokens")
        or (meta.get("input_token_details") or {}).get("cache_read")
        or 0
    )
    reasoning = (
        (raw.get("completion_tokens_details") or {}).get("reasoning_tokens")
        or (meta.get("output_token_details") or {}).get("reasoning")
        or 0
    )

    return TokenUsage(
        input=int(input_tokens or 0),
        output=int(output_tokens or 0),
        total=int(total or 0),
        cached=int(cached or 0),
        reasoning=int(reasoning or 0),
    )


def usage_from_raw(raw: dict[str, Any] | None) -> TokenUsage:
    """流式场景：usage 是最后一个 chunk 里的裸 dict，包一层复用同一套字段映射。

    流式没有 `AIMessage`，但字段名（prompt_tokens / prompt_cache_hit_tokens …）
    与非流式完全一致，所以不另写一份解析，避免两处口径慢慢漂开。
    """
    if not raw:
        return TokenUsage()
    return extract_usage(AIMessage(content="", response_metadata={"token_usage": raw}))


def finish_reason(message: Any) -> str:
    metadata = getattr(message, "response_metadata", None) or {}
    return str(metadata.get("finish_reason") or "stop")
