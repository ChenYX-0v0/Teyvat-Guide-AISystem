"""`/v1/search` 联网检索：Responses API + `web_search` 工具。

与 score / compose 的根本区别：**检索词不由我们给**。挂上 `web_search` 后模型
以 agent 方式自主多轮检索（实测一次请求会发 2 轮、改写 3-7 个 query），
再整合成一段带引用的回答。所以这里不试图控制检索过程，只做三件事：

1. 调一次；
2. 从 `output[]` 里拆出「答案」与「来源 URL」；
3. 把用量（含计费检索次数）原样报给业务服，便于对账。

来源只有 URL：`action.sources` 结构是 `{"type":"url","url":...}`，
协议层没有标题与发布时间，需要展示标题的调用方自己抓。
"""

from __future__ import annotations

import time

from openai import AsyncOpenAI

from app.core.logger import get_logger
from app.core.settings import Settings
from app.schemas.news import TokenUsage
from app.schemas.search import SearchData, SearchRequest, SearchSource

_log = get_logger()

TOOL_WEB_SEARCH = {"type": "web_search"}

# 检索是为了「核实一条新闻」，不是写报告：不约束的话模型会输出上千字，
# 单次请求能拖到 50s 以上，逼近业务服的超时线。压到 200 字量级后稳定很多。
SEARCH_INSTRUCTIONS = (
    "用简体中文简要作答，控制在 150 字以内：先给一句话结论，再列 2-3 条关键事实。"
    "不要写导语、不要分很多小节、不要重复来源列表。"
)


def _answer_of(payload: dict) -> str:
    """答案在 `type=message` 的 content 块里；reasoning 与 tool 调用不算答案。"""
    parts: list[str] = []
    for item in payload.get("output") or []:
        if item.get("type") != "message":
            continue
        for block in item.get("content") or []:
            text = block.get("text")
            if text:
                parts.append(str(text))
    return "".join(parts).strip()


def _collect(payload: dict) -> tuple[list[SearchSource], list[str]]:
    """把每轮 `web_search_call` 的来源与检索词合并去重。"""
    sources: list[SearchSource] = []
    queries: list[str] = []
    seen_url: set[str] = set()
    seen_query: set[str] = set()

    for item in payload.get("output") or []:
        if item.get("type") != "web_search_call":
            continue
        action = item.get("action") or {}
        for raw in action.get("queries") or []:
            query = str(raw).strip()
            if query and query not in seen_query:
                seen_query.add(query)
                queries.append(query)
        for raw in action.get("sources") or []:
            url = str((raw or {}).get("url") or "").strip()
            if url and url not in seen_url:
                seen_url.add(url)
                sources.append(SearchSource(url=url))
    return sources, queries


def _usage_of(payload: dict) -> tuple[TokenUsage, int]:
    """`x_tools.web_search.count` 是计费检索次数；`num_requests` 在 tool_usage 里，两者都有。"""
    usage = payload.get("usage") or {}
    input_details = usage.get("input_tokens_details") or {}
    output_details = usage.get("output_tokens_details") or {}
    x_tools = usage.get("x_tools") or {}
    web_search = x_tools.get("web_search") or {}
    count = int(web_search.get("count") or 0)

    tokens = TokenUsage(
        input=int(usage.get("input_tokens") or 0),
        output=int(usage.get("output_tokens") or 0),
        total=int(usage.get("total_tokens") or 0),
        cached=int(input_details.get("cached_tokens") or 0),
        reasoning=int(output_details.get("reasoning_tokens") or 0),
    )
    if not count:
        tool_usage = payload.get("tool_usage") or {}
        count = int((tool_usage.get("web_search") or {}).get("num_requests") or 0)
    return tokens, count


async def run_search(settings: Settings, req: SearchRequest) -> SearchData:
    model = settings.search_model or settings.llm_model
    started = time.perf_counter()

    async with AsyncOpenAI(
        api_key=settings.deepseek_api_key,
        base_url=settings.deepseek_base_url,
        timeout=settings.llm_timeout_seconds,
        max_retries=settings.llm_max_retries,
    ) as client:
        response = await client.responses.create(
            model=model,
            instructions=SEARCH_INSTRUCTIONS,
            input=req.query,
            tools=[TOOL_WEB_SEARCH],
        )

    payload = response.model_dump()
    answer = _answer_of(payload)
    sources, queries = _collect(payload)
    tokens, count = _usage_of(payload)
    elapsed_ms = int((time.perf_counter() - started) * 1000)

    if len(sources) > req.maxSources:
        sources = sources[: req.maxSources]

    _log.info(
        "search.completed",
        request_id=req.requestId,
        model=model,
        status=payload.get("status"),
        sources=len(sources),
        queries=len(queries),
        web_search_requests=count,
        elapsed_ms=elapsed_ms,
    )

    if not answer and not sources:
        # 空答案 + 空来源：多半是模型没触发检索或上游异常，让业务服能明确区分
        _log.warning("search.empty", request_id=req.requestId, status=payload.get("status"))

    return SearchData(
        answer=answer,
        sources=sources,
        queries=queries,
        usage=tokens,
        webSearchRequests=count,
        elapsedMs=elapsed_ms,
        model=model,
    )
