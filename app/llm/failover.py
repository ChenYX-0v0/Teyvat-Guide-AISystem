"""主备切换：主供应商不可用时自动落到备用，业务代码无感。

切换的判定口径（**只切这几种，参数错和业务错绝不切**）：

- 鉴权失败 401/403（key 过期 / 配额被停）
- 端点不存在 404（换供应商后路径不同、或模型名在该家没有）
- 限流 429、上游 5xx / 504
- 连接层错误：超时、DNS、TLS、连接被拒

400 这类是我们自己请求写错了，换一家只会同样报错，还可能把 bug 掩盖掉，所以直接抛。

流式的特殊处
------------
一旦已经往上游吐过字，就不能再切了 —— 切了会把用户已经看到的内容从头再讲一遍。
所以 `astream` 只有在「一个字都还没 yield」时才允许切换（见 `_Switchable`）。
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from typing import Any

import httpx
import openai
from langchain_core.messages import AIMessage

from app.core.logger import get_logger
from app.llm.providers import Provider

_log = get_logger()

# 这几类状态码换一家可能就好了；400/422 属于请求本身有问题，不切
_SWITCHABLE_STATUS = {401, 403, 404, 408, 409, 425, 429, 500, 502, 503, 504}


def _status_of(exc: BaseException) -> int | None:
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code
    if isinstance(exc, openai.APIStatusError):
        return exc.status_code
    return None


def is_switchable(exc: BaseException) -> bool:
    """这个异常值得换一路重试吗。"""
    status = _status_of(exc)
    if status is not None:
        return status in _SWITCHABLE_STATUS
    # 连接层：openai 的 APIConnectionError 覆盖 APITimeoutError；httpx 的覆盖各类 TransportError
    return isinstance(
        exc,
        (
            httpx.TransportError,
            httpx.TimeoutException,
            openai.APIConnectionError,
            openai.APITimeoutError,
            openai.InternalServerError,
        ),
    )


class FailoverChat:
    """把 N 路客户端排成一条链，按顺序尝试。

    `candidates` 里的元素只需实现 `ainvoke`（必需）/ `astream`（可选），
    所以 `ChatOpenAI` 与 `ReasoningChat` 都能直接放进来。
    """

    def __init__(self, candidates: Sequence[tuple[Provider, Any]], *, label: str) -> None:
        if not candidates:
            raise RuntimeError("FailoverChat 至少需要一路可用的供应商")
        self._candidates = list(candidates)
        self._label = label
        self._active = self._candidates[0][0]

    @property
    def model_name(self) -> str:
        """当前生效的模型名；切换后会变，所以每次取都读最新的。"""
        return self._active.model

    @property
    def provider_name(self) -> str:
        return self._active.name

    def _log_switch(self, failed: Provider, nxt: Provider, exc: BaseException) -> None:
        _log.warning(
            "llm.provider_failed",
            scene=self._label,
            provider=failed.name,
            fallback=nxt.name,
            status=_status_of(exc),
            error=f"{type(exc).__name__}: {str(exc)[:160]}",
        )

    async def ainvoke(self, messages: Sequence[Any]) -> AIMessage:
        last: BaseException | None = None
        for index, (provider, client) in enumerate(self._candidates):
            try:
                result = await client.ainvoke(messages)
            except Exception as exc:  # noqa: BLE001 —— 判定交给 is_switchable
                last = exc
                nxt = self._candidates[index + 1] if index + 1 < len(self._candidates) else None
                if nxt is None or not is_switchable(exc):
                    raise
                self._log_switch(provider, nxt[0], exc)
                continue
            self._active = provider
            if index:
                _log.info(
                    "llm.failover_used",
                    scene=self._label,
                    provider=provider.name,
                    model=provider.model,
                )
            return result
        raise last  # pragma: no cover —— 循环要么 return 要么 raise

    async def astream(self, messages: Sequence[Any]) -> AsyncIterator[dict[str, Any]]:
        last: BaseException | None = None
        for index, (provider, client) in enumerate(self._candidates):
            emitted = False
            try:
                async for event in client.astream(messages):
                    emitted = True
                    yield event
            except Exception as exc:  # noqa: BLE001
                last = exc
                nxt = self._candidates[index + 1] if index + 1 < len(self._candidates) else None
                # 已经吐过字就不切：重放会让用户看到重复内容
                if emitted or nxt is None or not is_switchable(exc):
                    raise
                self._log_switch(provider, nxt[0], exc)
                continue
            self._active = provider
            if index:
                _log.info(
                    "llm.failover_used",
                    scene=self._label,
                    provider=provider.name,
                    model=provider.model,
                )
            return
        raise last  # pragma: no cover
