"""对外契约模型：四个新闻任务接口（`/v1/score`、`/v1/compose`、`/v1/qa`、`/v1/layout`）。

契约与 `ai/02-新闻Agent设计.md` 逐字段对齐，字段名直接用 camelCase（与本仓既有
`finishReason` / `offTopic` 的写法一致），业务服不需要再做一次命名转换。

两类模型刻意分开
----------------
- **请求 / 响应**（`extra="forbid"`）：契约收紧，多传字段直接 400（`ai/01` §4.3）。
- **模型输出**（`extra="ignore"` + 全可选）：模型的产出要**先过规则再定生死**——
  一条越界不该让整个请求失败，规则丢弃的部分进 `droppedByRule`（`ai/02` §2）。
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

_DATE = r"^\d{4}-\d{2}-\d{2}$"


class TokenUsage(BaseModel):
    """一次生成（或一次请求内多次生成之和）的 token 用量。"""

    input: int = 0
    output: int = 0
    total: int = 0
    cached: int = 0
    """命中的前缀缓存 tokens —— 单价约为未命中的 1/50，必须单独统计。"""
    reasoning: int = 0


class DroppedItem(BaseModel):
    articleId: int
    reason: str


# ---------------------------------------------------------------- score


class ScoreArticle(BaseModel):
    """候选文章：`excerpt ≤ 400 字` 由摘要阶段保证，这里只做兜底截断。"""

    model_config = ConfigDict(extra="ignore")

    articleId: int
    title: str = Field(min_length=1, max_length=300)
    excerpt: str | None = Field(default=None, max_length=1200)
    publishedAt: str | None = None
    source: str | None = None
    weight: int | None = Field(default=None, ge=0, le=1000)


class ScoreRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    requestId: str = Field(min_length=1, max_length=64)
    domain: str = Field(min_length=1, max_length=32)
    date: str = Field(pattern=_DATE)
    poolSize: int = Field(default=20, ge=1, le=30)
    articles: list[ScoreArticle] = Field(min_length=1, max_length=30)
    """单次最多 30 条（`ai/02` §2 批量策略），超出由业务服先截断。"""


class ScoreCandidate(BaseModel):
    articleId: int
    score: int = Field(ge=0, le=100)
    keyFact: str
    reason: str | None = None


class ScoreData(BaseModel):
    domain: str
    candidates: list[ScoreCandidate]
    dropped: list[DroppedItem] = Field(default_factory=list)
    """模型自己说明的"和第 X 条同一事件"。"""
    droppedByRule: list[DroppedItem] = Field(default_factory=list)
    """被服务端规则丢弃的（编造的 id、越界分数、重复 keyFact）——便于定位提示词问题。"""
    tokens: TokenUsage = Field(default_factory=TokenUsage)
    elapsedMs: int = 0
    model: str = ""


class _ScoreCandidateRaw(BaseModel):
    model_config = ConfigDict(extra="ignore")

    articleId: int | None = None
    score: float | None = None
    keyFact: str | None = None
    reason: str | None = None


class ScoreModelOutput(BaseModel):
    model_config = ConfigDict(extra="ignore")

    candidates: list[_ScoreCandidateRaw] = Field(default_factory=list)
    dropped: list[_ScoreCandidateRaw] = Field(default_factory=list)


# ---------------------------------------------------------------- compose


class ComposeProfile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    domains: dict[str, int] = Field(default_factory=dict)
    density: Literal["compact", "standard"] = "standard"
    tone: str = "neutral"
    wantWhy: bool = True


class ComposeCandidate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    articleId: int
    domain: str
    score: int = Field(ge=0, le=100)
    keyFact: str
    reason: str | None = None
    title: str
    source: str | None = None


class ComposeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    requestId: str = Field(min_length=1, max_length=64)
    date: str = Field(pattern=_DATE)
    profile: ComposeProfile
    candidates: list[ComposeCandidate] = Field(min_length=1, max_length=60)


class ComposeStyle(BaseModel):
    """两步里的第 1 步产出：**显式约束**，让业务服能用同一份约束做确定性校验。"""

    maxHeadlineChars: int = Field(default=45, ge=8, le=120)
    maxFactChars: int = Field(default=120, ge=20, le=400)
    maxWhyChars: int = Field(default=60, ge=10, le=200)
    mustContainNumber: bool = True
    tone: str = "neutral"
    totalCharsBudget: int = Field(default=640, ge=120, le=2000)


class ComposeItem(BaseModel):
    articleId: int
    rank: int = Field(ge=1)
    domain: str
    headline: str
    fact: str
    why: str | None = None
    violations: list[str] = Field(default_factory=list)
    """超限项：`headline 52/45` 这种，业务服按 `rules.py` 决定保留或记 warn。"""


class ComposeData(BaseModel):
    title: str
    quote: str | None = None
    items: list[ComposeItem]
    constraints: ComposeStyle
    rewrites: int = 0
    """实际发生的重写次数（0 或 1，与 `ai/02` §3.2 的"一次自检 + 一次重写"对应）。"""
    violations: list[str] = Field(default_factory=list)
    tokens: TokenUsage = Field(default_factory=TokenUsage)
    elapsedMs: int = 0
    model: str = ""


class ComposePmOutput(BaseModel):
    """第 1 步（PM）的宽松形态：数值缺失时用默认约束补齐，不因此整单失败。"""

    model_config = ConfigDict(extra="ignore")

    quota: int | None = None
    style: dict = Field(default_factory=dict)


class _ComposeItemRaw(BaseModel):
    model_config = ConfigDict(extra="ignore")

    articleId: int | None = None
    rank: int | None = None
    domain: str | None = None
    headline: str | None = None
    fact: str | None = None
    why: str | None = None


class ComposeEditorOutput(BaseModel):
    model_config = ConfigDict(extra="ignore")

    title: str | None = None
    quote: str | None = None
    items: list[_ComposeItemRaw] = Field(default_factory=list)


# ---------------------------------------------------------------- qa


class QaEvidence(BaseModel):
    model_config = ConfigDict(extra="forbid")

    evidenceId: str = Field(min_length=1, max_length=64)
    text: str = Field(min_length=1, max_length=2000)


class QaItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    itemRank: int
    headline: str
    fact: str
    evidenceCandidates: list[QaEvidence] = Field(default_factory=list, max_length=10)


class QaRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    requestId: str = Field(min_length=1, max_length=64)
    items: list[QaItem] = Field(min_length=1, max_length=20)


class QaIssue(BaseModel):
    itemRank: int
    severity: Literal["block", "warn", "info"] = "info"
    kind: str = "fact"
    message: str
    evidenceId: str | None = None
    quote: str | None = None
    downgradedFrom: str | None = None
    """被规则降级的原始 severity（`block → warn`），便于观察模型是否爱随口毙稿。"""


class QaData(BaseModel):
    issues: list[QaIssue]
    tokens: TokenUsage = Field(default_factory=TokenUsage)
    elapsedMs: int = 0
    model: str = ""


class _QaIssueRaw(BaseModel):
    model_config = ConfigDict(extra="ignore")

    itemRank: int | None = None
    severity: str | None = None
    kind: str | None = None
    message: str | None = None
    evidenceId: str | None = None
    quote: str | None = None


class QaModelOutput(BaseModel):
    model_config = ConfigDict(extra="ignore")

    issues: list[_QaIssueRaw] = Field(default_factory=list)


# ---------------------------------------------------------------- layout


class LayoutInputItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    rank: int = Field(ge=1)
    domain: str = Field(min_length=1, max_length=32)
    headline: str
    fact: str
    why: str | None = None
    source: str | None = None


class LayoutRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    requestId: str = Field(min_length=1, max_length=64)
    date: str = Field(pattern=_DATE)
    title: str
    quote: str | None = None
    items: list[LayoutInputItem] = Field(min_length=1, max_length=40)
    domainLabels: dict[str, str] = Field(default_factory=dict)
    """栏目中文名由业务服给（"ai-infra" → "AI 基建"）；B 不维护业务词表。"""
    shortVersion: bool = False


class LayoutHeader(BaseModel):
    title: str
    quote: str | None = None


class LayoutItem(BaseModel):
    rank: int
    headline: str
    fact: str
    why: str | None = None
    source: str | None = None


class LayoutSection(BaseModel):
    domain: str
    label: str
    items: list[LayoutItem]


class LayoutData(BaseModel):
    date: str
    header: LayoutHeader
    sections: list[LayoutSection]
    footer: str
    shortVersion: bool


# ---------------------------------------------------------------- 公共规则


def normalize_key(text: str) -> str:
    """去重用的归一化：去掉空白与标点，只留中英文数字。

    「同一事件」的判定用 `keyFact` 的近似重复（`ai/02` §2 同事件去重），
    归一化后再比，避免"标点/空格不同"被当成两条。
    """
    return "".join(ch for ch in (text or "").lower() if ch.isalnum())
