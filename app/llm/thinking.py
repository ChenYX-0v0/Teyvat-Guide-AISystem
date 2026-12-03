"""需要「思考过程」时的一次性调用器。

为什么不能直接用 `build_llm`：langchain-openai 解析响应时只保留 content 与少数
已知字段，上游返回的 `reasoning_content` 会被丢掉。实测同一请求，原始 HTTP 响应
里有完整的中文推理，而 `AIMessage.additional_kwargs` 里只剩 `refusal`。
思考过程要给用户看，就只能自己发一次 HTTP，再把推理塞回 `additional_kwargs`。

**只实现 `generate_json` 需要的 `ainvoke`**，其余能力一概不提供 —— 刻意做小，
避免有人拿它当通用客户端，绕过档位与重试那套口径。
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import httpx
from langchain_core.messages import AIMessage, BaseMessage

from app.core.settings import Settings
from app.llm.deepseek import resolve_provider_style, thinking_extra
from app.llm.invoke import text_of
from app.llm.profiles import Profile

_ROLE = {"system": "system", "human": "user", "ai": "assistant"}


class ReasoningChat:
    """把 Chat Completions 的 `reasoning_content` 一起带回来的最小适配器。"""

    def __init__(self, settings: Settings, profile: Profile) -> None:
        self._settings = settings
        self._profile = profile
        self._model = settings.llm_model

    @property
    def model_name(self) -> str:
        return self._model

    def _payload(self, messages: Sequence[BaseMessage]) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self._model,
            "messages": [
                {
                    "role": _ROLE.get(str(getattr(message, "type", "human")), "user"),
                    "content": text_of(message),
                }
                for message in messages
            ],
            # 千问用 enable_thinking、DeepSeek 用 thinking，差异收在 thinking_extra 里
            **thinking_extra(self._profile, resolve_provider_style(self._settings)),
        }
        # 思考模式下温度无效，传了也只会误导
        if not self._profile.thinking and self._profile.temperature is not None:
            body["temperature"] = self._profile.temperature
        return body

    async def ainvoke(self, messages: Sequence[BaseMessage]) -> AIMessage:
        settings = self._settings
        url = f"{settings.deepseek_base_url.rstrip('/')}/chat/completions"
        headers = {
            "Authorization": f"Bearer {settings.deepseek_api_key}",
            "Content-Type": "application/json",
        }

        async with httpx.AsyncClient(timeout=settings.llm_timeout_seconds) as client:
            response = await client.post(url, headers=headers, json=self._payload(messages))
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
