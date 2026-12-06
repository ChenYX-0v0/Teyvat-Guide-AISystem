"""`/v1/reply` 契约：结构化事实 → 一句话人话。

与其它几站的区别：输入**不是**用户原句，而是业务服执行完之后整理好的事实
（查到几条、今天有没有稿、卡在哪一步），输出是一段自然语言。

为什么措辞要单独一站：`/v1/route` 必须在查库之前就给出 intent，那一刻既没有
「查到几条」也没有「今天有没有稿」，硬让它说结果只能靠编。所以链路是
`route → A 执行 → reply 措辞`，B 不重新判意图、不查库、不补充事实。
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from app.schemas.news import TokenUsage
from app.schemas.router import RouteTurn


class ReplyRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    requestId: str = Field(min_length=1, max_length=64)
    intent: str = Field(min_length=1, max_length=32)
    message: str = Field(default="", max_length=2000)
    """用户**本轮**说的原话。

    没有它，措辞只能照着 `facts` 写：facts 一样，句子就一样——用户换个问法、
    追问、甚至抱怨「你没回答我的问题」，输出都不会变，看起来就是复读。
    默认空串是为了兼容旧调用方，但 A 必须传。
    """
    facts: dict[str, Any] = Field(default_factory=dict)
    """业务服给的事实。B 只读不改，也不许在措辞里添加事实里没有的内容。"""
    history: list[RouteTurn] = Field(default_factory=list)
    """本轮之前的几句，用来接「那个」「就它」。"""
    maxChars: int = Field(default=120, ge=40, le=300)
    model: str = Field(default="", max_length=80)
    """与 route 一致：`provider:model`，空串用部署默认。"""


class ReplyModelOutput(BaseModel):
    model_config = ConfigDict(extra="ignore")

    reply: str | None = None


class ReplyData(BaseModel):
    reply: str
    tokens: TokenUsage = Field(default_factory=TokenUsage)
    elapsedMs: int = 0
    model: str = ""
