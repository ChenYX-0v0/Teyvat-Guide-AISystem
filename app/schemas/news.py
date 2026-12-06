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
    """候选文章：业务服送正文前 900 字（`MAX_EXCERPT_CHARS`），这里只做兜底截断。"""

    model_config = ConfigDict(extra="ignore")

    articleId: int
    title: str = Field(min_length=1)
    excerpt: str | None = None
    publishedAt: str | None = None
    source: str | None = None
    weight: int | None = Field(default=None, ge=0, le=1000)


class ScoreRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    requestId: str = Field(min_length=1, max_length=64)
    domain: str = Field(min_length=1, max_length=32)
    date: str = Field(pattern=_DATE)
    poolSize: int = Field(default=20, ge=1)
    articles: list[ScoreArticle] = Field(min_length=1)
    """单次最多 120 条。

    原上限 30 是「一领域一次检索、只喂 20 条」时代的产物。取料改成
    「领域 × 细分话题」并发之后，一领域能拿到几十上百条，卡在 30 会让
    fan-out 多抓的料在这里再截一刀（见 `teyvat-docs/daily-brief/13` §7.3）。
    """
    focus: str = Field(default="")
    """本次出稿的**用户手填**特别关注点。

    只影响选稿权重：相关的提分、无关的降权，不改条数与格式约束。
    空串 = 按领域默认口径打分。
    """
    domainStandard: str = Field(default="")
    """领域预设里的**选稿标准**（业务服 `DomainPreset.skill.picks`）。

    与 `focus` 刻意分成两个字段：picks 是该领域长期稳定的判据（「一手信源与官方公告
    优先；泄露与「舅舅党」只能作旁证」），focus 是用户这一次的临时要求。
    混在一个字段里会出现「用户一填，领域标准就没了」。
    """
    domainLabel: str = Field(default="", max_length=32)
    """领域中文名（业务服维护，B 不建词表）。"""
    model: str = Field(default="", max_length=80)
    """`provider:model`，空串用部署默认主备。

    出稿三站（score / compose / qa）此前**没有这个字段**，前端选不了模型，
    也就没法拿同一份料对比千问与 DeepSeek 的成稿能力。
    """

    region: str = Field(default="", max_length=8)
    """本次的地域口径：`cn`=只要国内来源，`global`=只要海外来源，空=不限。

    与 focus 的分工：focus 是自由文本（模型自己权衡），region 是明确指令——
    打分站要据此给每条候选标注 `region`，业务服按它优先勾选。
    """


class ScoreCandidate(BaseModel):
    articleId: int
    score: int = Field(ge=0, le=100)
    keyFact: str
    titleCn: str = ""
    """简体中文标题，供业务服展示。

    产品语境是中文系统，候选池与长图都不该出现英文原句或繁体字。
    此前这个字段不存在，界面只能拿抓回来的页面原标题充数，于是出现
    「VALORANT Patch Notes 13.11」「台灣玩家課金撐起全球半壁江山！…」这类条目
    —— 模型其实已经把内容译成了简体（写在 keyFact 里），但展示层用的是原标题。
    转换交给模型，**服务端在规则层验收**：含繁体或整句英文就回退，不原样放行。
    """
    reason: str | None = None
    region: str = ""
    """这条候选的地域：`cn`（中国大陆）/ `global`（海外）/ 空（判断不了）。

    模型按来源与内容判断，业务服只做搬运与优先勾选，不自己猜。
    """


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
    reasoning: str = ""
    """模型的思考原文（出稿链全站开思考）。

    业务服（A）只做搬运：落库给「查看过程」页复盘「为什么这么排序」。
    不是给用户看的正文，也不进任何 prompt。
    """


class _ScoreCandidateRaw(BaseModel):
    model_config = ConfigDict(extra="ignore")

    articleId: int | None = None
    score: float | None = None
    keyFact: str | None = None
    titleCn: str | None = None
    reason: str | None = None
    region: str | None = None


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
    excerpt: str | None = None
    """正文切片（业务服送前 3000 字）。

    **这是成稿站能不能写出「一句话自解释」的前提**。此前只有打分站产出的 `keyFact`
    一行，编辑站等于在给一句话改写另一句话。三个站里只有它是倒挂的：选稿站 900 字、
    质检站 1500 字证据，唯独真正动笔的成稿站是 0。走到成稿的候选不超过 18 条，
    所以直接把正文给足。
    ⚠️ 配套看 `write.dynamic_tokens=20000`：预算低于实际长度时 `build_user_block`
    会**静默截断**，从响应里看不出任何区别。
    """

    conflicts: list[dict] | None = None

    """业务服的跨源核对结果：`[{kind, field, values, withArticleId, note}]`。

    `kind="number"` → 成稿时必须写明口径（如「按含变更批次口径 1978 款」），
    不许挑一个数当结论；`kind="duplicate"` → 同事件重复稿，优先合并而不是并列出两条。
    """


class ComposeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    requestId: str = Field(min_length=1, max_length=64)
    date: str = Field(pattern=_DATE)
    profile: ComposeProfile
    candidates: list[ComposeCandidate] = Field(min_length=1)
    styleGuides: dict[str, str] = Field(default_factory=dict)
    """领域 → 写作口径（业务服 `DomainPreset.skill.style`）。

    此前这段文案从未传给模型，结果每个领域写出来都是同一个口吻——
    体育该「不做胜负预测」、财经该「不给投资建议」，全都没生效。
    """
    model: str = Field(default="", max_length=80)
    """`provider:model`，空串用部署默认。"""



class ComposeStyle(BaseModel):
    """两步里的第 1 步产出：**显式约束**，让业务服能用同一份约束做确定性校验。"""

    maxHeadlineChars: int = Field(default=45, ge=8, le=120)
    maxFactChars: int = Field(default=120, ge=20, le=400)
    maxWhyChars: int = Field(default=60, ge=10, le=200)
    mustContainNumber: bool = True
    tone: str = "neutral"
    totalCharsBudget: int = Field(default=640, ge=0)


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
    reasoning: str = ""
    """PM + 编辑（含重写）的思考原文，按 `【PM】/【编辑】/【重写】` 分段拼接。"""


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
    text: str = Field(min_length=1)


class QaItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    itemRank: int
    headline: str
    fact: str
    evidenceCandidates: list[QaEvidence] = Field(default_factory=list)


class QaRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    requestId: str = Field(min_length=1, max_length=64)
    date: str = Field(default="", max_length=10)
    """这份稿的出稿日期，充当时效判断里的「今天」。

    此前质检请求里没有日期，模型就无法判断「已经过去的报名/考试通告不该上今天的稿」。
    空串表示不做时效判定。
    """
    items: list[QaItem] = Field(min_length=1)
    """整批一次给：判「重复内容」必须同时看到所有条目，逐条调用永远发现不了。"""
    model: str = Field(default="", max_length=80)
    """`provider:model`，空串用部署默认。"""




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
    reasoning: str = ""
    """质检的思考原文：为什么判 block、为什么降级，事后复盘就看这一段。"""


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
