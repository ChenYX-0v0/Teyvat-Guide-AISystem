"""`/v1/search` 联网检索。两条通道，按供应商二选一（`SEARCH_BACKEND`）：

- `responses`：Responses API + `web_search` 工具（DeepSeek/OpenAI 风格）。
- `chat`：Chat Completions + `enable_search`（千问 MaaS / DashScope 兼容模式）。

与 score / compose 的根本区别：**检索词不由我们给**。模型侧的检索是黑盒，
它自己决定搜什么、搜几轮，再整合成一段回答。所以这里只做三件事：

1. 调一次；
2. 拆出「答案」与「来源 URL」；
3. 把用量（含计费检索次数）原样报给业务服，便于对账。

来源形态两条通道不一样，这是实测结论，别再照文档猜：

- `responses`：结构化来源在 `output[]` 里 `type=web_search_call` 的
  `action.sources`，`{"type":"url","url":...}`，无标题无时间。
- `chat`：上游返回结构里 **没有** `search_info`、`message` 上也没有 `citations`／
  `annotations`，只有 `usage.x_tools.search.count` 能证明「确实搜了」。
  因此来源只能从正文里抽 URL —— `enable_source` 只影响正文是否带链接。
"""

from __future__ import annotations

import re
import time
import warnings
from datetime import datetime

import httpx
from openai import AsyncOpenAI

from app.core.logger import get_logger
from app.core.settings import Settings
from app.llm.failover import is_switchable
from app.llm.providers import Provider, require_chain
from app.schemas.news import TokenUsage
from app.schemas.search import SearchData, SearchRequest, SearchSource

_log = get_logger()

# 工具名两家不同，由 Provider.search_tool 带出来：千问 `web_search`、
# DeepSeek `deepseek_web_search`。写错不报错，只会被上游静默忽略。
#
# 强制检索（tool_choice）只对千问有效：只声明 tools 时，它会对「自认为知道」的问题
# 凭记忆作答（`web_search_call` 一条没有 → `sources` 为空）。DeepSeek 相反 ——
# `tool_choice` 指向这两个服务端工具会直接 400，是否搜索由模型自己判断。

# 检索是为了「核实一条新闻」，不是写报告：不约束的话模型会输出上千字，
# 单次请求能拖到 50s 以上，逼近业务服的超时线。压到 200 字量级后稳定很多。
SEARCH_INSTRUCTIONS = (
    "用简体中文简要作答，控制在 150 字以内：先给一句话结论，再列 2-3 条关键事实。"
    "不要写导语、不要分很多小节、不要重复来源列表。"
)

_WEEKDAY_CN = "一二三四五六日"


def _dated(instructions: str) -> str:
    """把「今天」注入检索指令：时效参照系不能靠模型自己猜。

    实测（2026-12-06）：不注入时 DeepSeek 把「最新」理解成它训练记忆里的某个随机
    时间点（一次是 7 月、一次是 3 月），返回清一色旧文；注入后检索词立刻落到当月的
    11/12 月，可判样本 0 条半年以上。千问改善小一点，新鲜占比仍从 30% 提到 81%。

    搜索是取料第一步，口径宽一点没关系（拿多不拿少），后续 `_load_articles` 再按
    出稿窗口精筛；这里给「最近 30 天」作宽松上限即可。日期每天变，所以每次现算。
    """
    today = datetime.now().astimezone()
    weekday = _WEEKDAY_CN[today.weekday()]
    return (
        f"今天是 {today.year}年{today.month}月{today.day}日（{today:%Y-%m-%d}，周{weekday}）。"
        f"只收集 {today:%Y-%m-%d} 起最近 30 天内发布的新闻；发布日期不明或更早的页面一律不要。"
        "找不到足够的新内容就少给几条，宁缺毋滥。\n"
        + instructions
    )

# chat 通道拿不到结构化来源，只能从正文抽。URL 后面常跟中文标点/括号，一并切掉。
_URL_PATTERN = re.compile(r"https?://[^\s<>\"'\\)\]]+")

# chat 通道必须显式索要链接：SEARCH_INSTRUCTIONS 里那句「不要重复来源列表」是给
# responses 通道写的（结构化来源另有出处），照抄过去会让模型一个字链接都不给。
CHAT_SEARCH_INSTRUCTIONS = (
    "用简体中文简要作答，控制在 150 字以内：先给一句话结论，再列 2-3 条关键事实。"
    "不要写导语、不要分很多小节。"
    "最后另起一行，用「来源：链接1 链接2」的形式给出你实际参考的来源链接，"
    "只给裸链接，不要加括号、不要编造链接。"
)


def resolve_search_backend(settings: Settings) -> str:
    """auto 一律走 Responses API —— 这是唯一能拿到结构化来源的通道。

    实测（千问 MaaS 兼容端点）：`responses.create` + `web_search` 返回 32 条
    `action.sources[].url`；而 `enable_search` 虽然真检索了，却只把片段塞进 prompt，
    既不回 `search_info` 也不回 `annotations`，来源只能靠模型在正文里写——
    实际它一个字链接都给不出（片段里没有 URL）。
    所以 chat 通道只留给「所在端点不支持 Responses API」时手动切换。
    """
    backend = (settings.search_backend or "auto").strip().lower()
    return backend if backend in {"chat", "responses"} else "responses"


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
    if not count:
        # DeepSeek 的服务端工具计在这里：{"tool_search": N, "tool_fetch": M}
        # 不兼容这一处，对账会显示「一次都没搜」而实际搜了 4 次
        server_tools = usage.get("server_tool_use") or {}
        count = int(server_tools.get("tool_search") or 0)
    return tokens, count


def _chat_usage_of(usage: dict) -> tuple[TokenUsage, int]:
    """chat 通道的用量是 chat 口径；`x_tools.search.count` 是唯一「真检索了」的证据。"""
    input_details = usage.get("prompt_tokens_details") or {}
    output_details = usage.get("completion_tokens_details") or {}
    tokens = TokenUsage(
        input=int(usage.get("prompt_tokens") or 0),
        output=int(usage.get("completion_tokens") or 0),
        total=int(usage.get("total_tokens") or 0),
        cached=int(input_details.get("cached_tokens") or 0),
        reasoning=int(output_details.get("reasoning_tokens") or 0),
    )
    count = int(((usage.get("x_tools") or {}).get("search") or {}).get("count") or 0)
    return tokens, count


def _sources_of_text(text: str, limit: int) -> list[SearchSource]:
    """从正文抽链接。`enable_source` 只保证正文带链接，不保证有结构化字段。"""
    sources: list[SearchSource] = []
    seen: set[str] = set()
    for raw in _URL_PATTERN.findall(text or ""):
        url = raw.rstrip(".,;:!?，。；：！？、）】」》")
        if url and url not in seen:
            seen.add(url)
            sources.append(SearchSource(url=url))
            if len(sources) >= limit:
                break
    return sources


async def _search_chat(settings: Settings, req: SearchRequest, provider: Provider) -> dict:
    body: dict = {
        "model": provider.model_for_search(),
        "messages": [
            {"role": "system", "content": _dated(CHAT_SEARCH_INSTRUCTIONS)},
            {"role": "user", "content": req.query},
        ],
        "stream": False,
        "enable_search": True,
        # 不打开这个，用量里就没有 x_tools.search，无法区分「没搜」和「搜了没用上」
        "include_tool_usage": True,
        "search_options": {
            "search_strategy": (settings.search_strategy or "turbo").strip().lower(),
            "forced_search": settings.search_forced,
            "enable_source": True,
        },
    }
    # 千问思考档会先写一大段推理再检索，检索场景纯属浪费 token
    if provider.style == "qwen":
        body["enable_thinking"] = False

    async with httpx.AsyncClient(timeout=settings.llm_timeout_seconds) as client:
        resp = await client.post(
            f"{provider.base_url.rstrip('/')}/chat/completions",
            json=body,
            headers={"Authorization": f"Bearer {provider.api_key}"},
        )
    resp.raise_for_status()
    payload = resp.json()
    if payload.get("error"):
        raise RuntimeError(f"search upstream error: {str(payload['error'])[:200]}")
    return payload


def _chat_result(
    payload: dict, limit: int
) -> tuple[str, list[SearchSource], list[str], TokenUsage, int]:
    message = ((payload.get("choices") or [{}])[0]).get("message") or {}
    answer = str(message.get("content") or "").strip()

    sources: list[SearchSource] = []
    seen: set[str] = set()
    queries: list[str] = []

    # 部分部署（原生 DashScope）会在顶层/ output 里回 search_info，有就优先用结构化来源
    info = payload.get("search_info") or (payload.get("output") or {}).get("search_info") or {}
    for raw in info.get("search_results") or []:
        item = raw or {}
        url = str(item.get("url") or "").strip()
        if url and url not in seen:
            seen.add(url)
            sources.append(SearchSource(url=url))
        query = str(item.get("query") or "").strip()
        if query and query not in queries:
            queries.append(query)

    for source in _sources_of_text(answer, limit):
        if source.url not in seen:
            seen.add(source.url)
            sources.append(source)

    tokens, count = _chat_usage_of(payload.get("usage") or {})
    return answer, sources[:limit], queries, tokens, count


async def _search_responses(settings: Settings, req: SearchRequest, provider: Provider) -> dict:
    kwargs: dict = {
        "model": provider.model_for_search(),
        "instructions": _dated(SEARCH_INSTRUCTIONS),
        "input": req.query,
        "tools": [{"type": provider.search_tool}],
    }
    if provider.style == "qwen":
        # 千问不强制就会凭记忆作答；DeepSeek 指定 tool_choice 直接 400，只能不传
        kwargs["tool_choice"] = {"type": provider.search_tool}

    async with AsyncOpenAI(
        api_key=provider.api_key,
        base_url=provider.base_url,
        timeout=settings.llm_timeout_seconds,
        max_retries=settings.llm_max_retries,
    ) as client:
        with warnings.catch_warnings():
            # `tool_choice={"type":"web_search"}` 不在 SDK 的 ToolChoice 联合类型里，
            # 每次请求都会刷一屏 Pydantic 序列化警告；上游其实认这个形态（实测可用），
            # 不滤掉会把真正的报错埋掉。
            warnings.filterwarnings("ignore", message="Pydantic serializer warnings")
            response = await client.responses.create(**kwargs)
            return response.model_dump()


async def run_search(settings: Settings, req: SearchRequest) -> SearchData:
    """按主备链检索：抛错切下一家；**没真正搜到东西也算失败**，同样切下一家。

    第二点是检索特有的 —— 上游把 `web_search` 静默忽略时 HTTP 仍是 200，
    只有 `web_search_call` / `x_tools` 能看出来。实测 DeepSeek 官方就是这种：
    `status=completed`、`input_tokens=52`、一条来源都没有。以 HTTP 码判成功会漏掉它。
    """
    chain = require_chain(settings, for_search=True)
    backend = resolve_search_backend(settings)
    started = time.perf_counter()

    answer, sources, queries = "", [], []
    tokens, count, status = TokenUsage(), 0, "failed"
    provider_used, model = chain[0], chain[0].model_for_search()

    for index, provider in enumerate(chain):
        model = provider.model_for_search()
        try:
            if backend == "chat":
                payload = await _search_chat(settings, req, provider)
                answer, sources, queries, tokens, count = _chat_result(payload, req.maxSources)
                status = "completed"
            else:
                payload = await _search_responses(settings, req, provider)
                answer = _answer_of(payload)
                sources, queries = _collect(payload)
                tokens, count = _usage_of(payload)
                status = payload.get("status") or "completed"
                if len(sources) > req.maxSources:
                    sources = sources[: req.maxSources]
        except Exception as exc:  # noqa: BLE001 —— 判定交给 is_switchable
            nxt = chain[index + 1] if index + 1 < len(chain) else None
            if nxt is None or not is_switchable(exc):
                raise
            _log.warning(
                "search.provider_failed",
                request_id=req.requestId,
                provider=provider.name,
                fallback=nxt.name,
                error=f"{type(exc).__name__}: {str(exc)[:160]}",
            )
            continue

        provider_used = provider
        if count or sources:
            break

        nxt = chain[index + 1] if index + 1 < len(chain) else None
        if nxt is None:
            break
        _log.warning(
            "search.without_results",
            request_id=req.requestId,
            provider=provider.name,
            fallback=nxt.name,
            status=status,
            sources=len(sources),
            web_search_requests=count,
        )

    elapsed_ms = int((time.perf_counter() - started) * 1000)

    _log.info(
        "search.completed",
        request_id=req.requestId,
        model=model,
        provider=provider_used.name,
        backend=backend,
        status=status,
        sources=len(sources),
        queries=len(queries),
        web_search_requests=count,
        elapsed_ms=elapsed_ms,
    )

    if not answer and not sources:
        # 空答案 + 空来源：多半是模型没触发检索或上游异常，让业务服能明确区分
        _log.warning("search.empty", request_id=req.requestId, status=status)

    return SearchData(
        answer=answer,
        sources=sources,
        queries=queries,
        usage=tokens,
        webSearchRequests=count,
        elapsedMs=elapsed_ms,
        model=model,
    )
