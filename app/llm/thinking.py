"""需要「思考过程」时的一次性调用器（同样带主备切换）。

为什么不能直接用 `build_llm`：langchain-openai 解析响应时只保留 content 与少数
已知字段，上游返回的 `reasoning_content` 会被丢掉。实测同一请求，原始 HTTP 响应
里有完整的中文推理，而 `AIMessage.additional_kwargs` 里只剩 `refusal`。
思考过程要给用户看，就只能自己发一次 HTTP，再把推理塞回 `additional_kwargs`。

**只实现 `generate_json` / 流式转发需要的 `ainvoke` 与 `astream`**，其余能力一概不提供
—— 刻意做小，避免有人拿它当通用客户端，绕过档位与重试那套口径。

双供应商：不传 `provider` 时按 `LLM_PRIMARY`/`LLM_FALLBACK` 建链，主挂了自动切备用；
流式一旦已经吐过字就不再切（重放会让用户看到重复内容）。
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Sequence
from typing import Any

import httpx
from langchain_core.messages import AIMessage, BaseMessage

from app.core.logger import get_logger
from app.core.settings import Settings
from app.llm.deepseek import thinking_extra
from app.llm.failover import is_switchable
from app.llm.invoke import text_of
from app.llm.profiles import Profile
from app.llm.providers import Provider, require_chain

_log = get_logger()

_ROLE = {"system": "system", "human": "user", "ai": "assistant"}


class ReasoningChat:
    """把 Chat Completions 的 `reasoning_content` 一起带回来的最小适配器。"""

    def __init__(
        self,
        settings: Settings,
        profile: Profile,
        provider: Provider | None = None,
        *,
        target: str = "",
        max_tokens: int | None = None,
    ) -> None:
        self._settings = settings
        self._profile = profile
        # 思考过程也占 completion 额度：上限不让改的话，推理一长正文就空了
        self._max_tokens = max_tokens or profile.max_tokens
        # provider 只在内部按链拆解时使用；外部调用一律不传，保持原有写法
        # target 是用户在对话里选的 `provider:model`，只影响谁排第一
        self._providers = (
            [provider] if provider is not None else require_chain(settings, prefer=target)
        )
        self._active = self._providers[0]

    @property
    def model_name(self) -> str:
        return self._active.model

    @property
    def provider_name(self) -> str:
        return self._active.name

    def _payload(self, messages: Sequence[BaseMessage], provider: Provider) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": provider.model,
            "messages": [
                {
                    "role": _ROLE.get(str(getattr(message, "type", "human")), "user"),
                    "content": text_of(message),
                }
                for message in messages
            ],
            "max_tokens": self._max_tokens,
            # 千问用 enable_thinking、DeepSeek 用 thinking，差异收在 thinking_extra 里
            **thinking_extra(self._profile, provider.style),
        }
        # 思考模式下温度无效，传了也只会误导
        if not self._profile.thinking and self._profile.temperature is not None:
            body["temperature"] = self._profile.temperature
        return body

    @staticmethod
    def _headers(provider: Provider) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {provider.api_key}",
            "Content-Type": "application/json",
        }

    def _url(self, provider: Provider) -> str:
        return f"{provider.base_url.rstrip('/')}/chat/completions"

    async def _stream_one(
        self, provider: Provider, messages: Sequence[BaseMessage]
    ) -> AsyncIterator[dict[str, Any]]:
        """单路的流式实现：事件形态见 `astream`。"""
        body = {
            **self._payload(messages, provider),
            "stream": True,
            # 不加这个，流式永远拿不到 usage；A 侧的成本统计会全是 0
            "stream_options": {"include_usage": True},
        }

        async with httpx.AsyncClient(timeout=self._settings.llm_timeout_seconds) as client:
            async with client.stream(
                "POST", self._url(provider), headers=self._headers(provider), json=body
            ) as response:
                if response.status_code >= 400:
                    # 先把错误体读完再抛：连接是流式的，不读完上游会一直挂着
                    detail = (await response.aread()).decode("utf-8", "replace")[:300]
                    raise httpx.HTTPStatusError(
                        f"上游返回 HTTP {response.status_code}：{detail}",
                        request=response.request,
                        response=response,
                    )

                async for line in response.aiter_lines():
                    if not line or not line.startswith("data:"):
                        continue
                    chunk_text = line[5:].strip()
                    if chunk_text == "[DONE]":
                        break
                    try:
                        chunk = json.loads(chunk_text)
                    except ValueError:
                        # 单块坏掉不该让整条流失败，跳过去继续
                        continue

                    if chunk.get("usage"):
                        yield {"type": "usage", "data": chunk["usage"]}

                    for choice in chunk.get("choices") or []:
                        delta = choice.get("delta") or {}
                        # DeepSeek / 千问兼容模式都在 reasoning_content；换个上游可能是 reasoning
                        reasoning = delta.get("reasoning_content") or delta.get("reasoning")
                        if reasoning:
                            yield {"type": "reasoning", "text": str(reasoning)}
                        content = delta.get("content")
                        if content:
                            yield {"type": "content", "text": str(content)}

    async def astream(self, messages: Sequence[BaseMessage]) -> AsyncIterator[dict[str, Any]]:
        """流式：逐块吐出思考与正文，最后一块带 usage。

        事件形态固定成下面三种，上层（`/v1/route/stream`、`/v1/reply/stream`）
        直接转发或丢弃，不要在这里加业务判断：

            {"type": "reasoning", "text": "……"}   思考增量
            {"type": "content",   "text": "……"}   正文增量
            {"type": "usage",    "data": {...}}   末尾一次（上游支持时）

        为什么不用 langchain 的 astream：同样是 `reasoning_content` 被丢掉，
        思考秋毫都要给前端看，只能自己解 SSE。
        """
        last: BaseException | None = None
        for index, provider in enumerate(self._providers):
            emitted = False
            try:
                async for event in self._stream_one(provider, messages):
                    emitted = True
                    yield event
            except Exception as exc:  # noqa: BLE001 —— 判定交给 is_switchable
                last = exc
                nxt = self._providers[index + 1] if index + 1 < len(self._providers) else None
                if emitted or nxt is None or not is_switchable(exc):
                    raise
                _log.warning(
                    "llm.provider_failed",
                    scene="reasoning:stream",
                    provider=provider.name,
                    fallback=nxt.name,
                    error=f"{type(exc).__name__}: {str(exc)[:160]}",
                )
                continue
            self._active = provider
            if index:
                _log.info("llm.failover_used", scene="reasoning:stream", provider=provider.name)
            return
        raise last  # pragma: no cover

    async def _invoke_one(self, provider: Provider, messages: Sequence[BaseMessage]) -> AIMessage:
        async with httpx.AsyncClient(timeout=self._settings.llm_timeout_seconds) as client:
            response = await client.post(
                self._url(provider),
                headers=self._headers(provider),
                json=self._payload(messages, provider),
            )
        response.raise_for_status()

        body = response.json()
        choice = (body.get("choices") or [{}])[0]
        message = choice.get("message") or {}
        return AIMessage(
            content=str(message.get("content") or ""),
            additional_kwargs={
                "reasoning_content": str(message.get("reasoning_content") or ""),
            },
            response_metadata={
                "token_usage": body.get("usage") or {},
                "finish_reason": choice.get("finish_reason") or "stop",
            },
        )

    async def ainvoke(self, messages: Sequence[BaseMessage]) -> AIMessage:
        last: BaseException | None = None
        for index, provider in enumerate(self._providers):
            try:
                message = await self._invoke_one(provider, messages)
            except Exception as exc:  # noqa: BLE001
                last = exc
                nxt = self._providers[index + 1] if index + 1 < len(self._providers) else None
                if nxt is None or not is_switchable(exc):
                    raise
                _log.warning(
                    "llm.provider_failed",
                    scene="reasoning:invoke",
                    provider=provider.name,
                    fallback=nxt.name,
                    error=f"{type(exc).__name__}: {str(exc)[:160]}",
                )
                continue
            self._active = provider
            if index:
                _log.info("llm.failover_used", scene="reasoning:invoke", provider=provider.name)
            return message
        raise last  # pragma: no cover


def build_reasoning_llm(
    settings: Settings,
    profile: Profile,
    *,
    max_tokens: int | None = None,
    target: str = "",
) -> ReasoningChat:
    """出稿链专用：要思考原文，就用这个，不要用 `build_llm`。

    区别只在一点：`langchain-openai` 会把上游的 `reasoning_content` 丢掉，
    而 `ReasoningChat` 自己解 HTTP，把它塞回 `additional_kwargs`，
    `generate_json(capture=...)` 才能取到完整推理。主备切换由它内部负责。
    """
    return ReasoningChat(settings, profile, target=target, max_tokens=max_tokens)
