"""`/v1/route` 契约：把用户一句话翻成「意图 + 槽位」。

这是唯一一个"模型输出直接决定业务分支"的接口，所以比 score/compose 更收紧：

- `intent` 必须落在 A 能执行的枚举里，越界一律降级 `help`；
- 意图要求的必填槽位缺失时，**弃用模型的判断**，由规则降级并说明缺什么；
- 槽位全部可空——模型只填它真听到的东西，猜的部分由 A 追问用户。

执行权在业务服：A 拿到 intent 后自己查库 / 弹确认卡 / 触发流水线，
B 不改数据库、不碰业务规则（`ai/01` §2）。
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from app.schemas.news import TokenUsage

Intent = Literal[
    "generate",
    "remake",
    "runs",
    "today",
    "brief_lookup",
    "domain_create",
    "source_create",
    "news_check",
    "help",
]

INTENTS: tuple[str, ...] = (
    "generate",
    "remake",
    "runs",
    "today",
    "brief_lookup",
    "domain_create",
    "source_create",
    "news_check",
    "help",
)


class RouteContext(BaseModel):
    """业务服带过来的现状，避免模型问早就知道的事。"""

    model_config = ConfigDict(extra="ignore")

    today: str | None = None
    """业务服本地日期（YYYY-MM-DD），用来换算「昨天」「上周五」。"""
    domains: list[str] = Field(default_factory=list)
    """已存在的领域 key，用来判断 source_create 该挂到哪。"""
    briefDates: list[str] = Field(default_factory=list)
    """最近几份草稿的日期，供 brief_lookup 参考。"""
    articleCount: int | None = None


class RouteRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    requestId: str = Field(min_length=1, max_length=64)
    message: str = Field(min_length=1, max_length=2000)
    context: RouteContext | None = None
    # 用户在当前这一句上点了「深度思考」：开思考并把推理过程回传。
    # 默认关——思考会变慢，只在该看的场景才开。
    thinking: bool = False


class RouteModelOutput(BaseModel):
    """模型产出：全可选，先过规则再定生死。"""

    model_config = ConfigDict(extra="ignore")

    intent: str | None = None
    reply: str | None = None
    confidence: float | None = None

    domainName: str | None = None
    domainKey: str | None = None
    domainSkill: str | None = None

    sourceUrl: str | None = None
    sourceName: str | None = None
    sourceDomain: str | None = None

    briefDate: str | None = None
    briefKeyword: str | None = None

    newsQuery: str | None = None


class RouteData(BaseModel):
    intent: str
    reply: str
    slots: dict[str, Any] = Field(default_factory=dict)
    confidence: float = 0.0
    tokens: TokenUsage = Field(default_factory=TokenUsage)
    elapsedMs: int = 0
    model: str = ""
    # 思考模式的原始推理文本（未开思考时为空串）。给人看的，不参与任何判断。
    reasoning: str = ""
