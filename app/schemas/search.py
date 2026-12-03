"""`/v1/search` 契约：一句话 → 联网检索答案 + 来源链接。

和 `/v1/route` 的差别：route 输出的是被严格校验的 JSON，这里的答案是一段
自然语言 markdown。所以**不做 schema 校验**，只保证「答案」与「来源」两件事
分开返回，让业务服能分别处理（答案给人看，链接给前端渲染）。
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from app.schemas.news import TokenUsage


class SearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    requestId: str = Field(min_length=1, max_length=64)
    query: str = Field(min_length=1, max_length=500)
    maxSources: int = Field(default=12, ge=1, le=30)


class SearchSource(BaseModel):
    """协议只给 URL，没有标题/摘要/发布时间 —— 要标题得业务服自己抓。"""

    url: str


class SearchData(BaseModel):
    answer: str = ""
    sources: list[SearchSource] = Field(default_factory=list)
    # 模型自己改写的检索词，回传便于排查「为什么搜成这样」
    queries: list[str] = Field(default_factory=list)
    usage: TokenUsage = Field(default_factory=TokenUsage)
    webSearchRequests: int = 0
    elapsedMs: int = 0
    model: str = ""
