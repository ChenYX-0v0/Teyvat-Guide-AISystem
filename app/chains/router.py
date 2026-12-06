"""`/v1/route` 意图路由：一句话 → 意图 + 槽位。

模型只负责"听懂"，**执行权一律留给业务服**。本模块做三件事：

1. 拼上下文（今天是几号、已有哪些领域、最近几份草稿），让模型能换算日期；
2. 调一次结构化输出；
3. 过一遍确定性规则——这一层不信任模型自述（和 `score` 同一套口径）：

| 规则 | 处置 |
| --- | --- |
| `intent` 不在枚举里 | 降级 `help` |
| `domain_create` 没给 `domainName` | 降级 `help`，reply 改为追问领域名 |
| `source_create` 既没 `sourceUrl` 也没 `sourceName` | 降级 `help`，reply 改为追问源名 |
| `source_create` 只有名字没链接 | 放行，`slots.needsUrl=true`，由 A 联网找地址并校验 |
| `brief_lookup` 既没日期也没关键词 | 降级 `today`（能直接给今天的稿子） |
| `news_check` 没给 `newsQuery` | 用整句原文兜底 |

为什么宁可降级也不硬跑：意图判错会写错库（比如把"加个源"当成"加个领域"），
而追问一次的成本远低于回滚一条脏数据。
"""

from __future__ import annotations

import time
from collections.abc import AsyncIterator
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import ValidationError

from app.chains.assembly import SCENE_ROUTE, build_user_block, dynamic_budget, load_scene
from app.core.logger import get_logger
from app.core.metrics import record_completion
from app.core.settings import Settings
from app.llm.deepseek import build_llm
from app.llm.invoke import usage_from_raw
from app.llm.profiles import with_thinking
from app.llm.structured import StructuredOutputError, generate_json, parse_json_object
from app.llm.thinking import ReasoningChat
from app.schemas.news import TokenUsage
from app.schemas.router import INTENTS, RouteData, RouteModelOutput, RouteRequest
from app.store.prompt_store import PromptStoreService

_log = get_logger()

_ASK_DOMAIN = "可以，告诉我领域叫什么、想关注什么方面，我来建。"
_ASK_URL = "可以，说一下要加哪个源（有 RSS 链接就直接给我），我来加。"

# 思考内容要直接给人看，不约束的话常混进整段英文推理
_THINKING_LANGUAGE = (
    "【思考语言】内部推理过程一律使用简体中文，不要出现英文推理段落。"
)


def _render_context(req: RouteRequest) -> str:
    ctx = req.context
    lines = [f"用户这句话：{req.message}"]
    if ctx is None:
        return "\n".join(lines)

    if ctx.history:
        lines.append("本轮之前聊过的几句（由旧到新，只用来理解「那个」「刚才那份」）：")
        for turn in ctx.history[-8:]:
            who = "用户" if turn.role == "user" else "助手"
            lines.append(f"- {who}：{turn.content.strip()[:300]}")
    if ctx.today:
        lines.append(f"今天是：{ctx.today}")
    if ctx.domains:
        lines.append(f"已有领域 key：{', '.join(ctx.domains[:20])}")
    if ctx.briefDates:
        lines.append(f"最近草稿日期：{', '.join(ctx.briefDates[:10])}")
    if ctx.articleCount is not None:
        lines.append(f"素材库现有文章数：{ctx.articleCount}")
    if not ctx.webEnabled:
        # 只在关掉时写一行：这个开关默认开，写进常态上下文只会白占 token，
        # 还会让前缀缓存每次都差一点
        lines.append("联网检索：用户已关闭（只能查素材库，别说「我去联网」）")
    return "\n".join(lines)


def _is_url(value: str | None) -> bool:
    return bool(value) and value.strip().lower().startswith(("http://", "https://"))


def _apply_rules(req: RouteRequest, out: RouteModelOutput) -> tuple[str, dict, str]:
    """把模型产出收敛成可执行的 (intent, slots, reply)。"""
    intent = (out.intent or "").strip().lower()
    reply = (out.reply or "").strip()

    if intent not in INTENTS:
        _log.info("route.intent_invalid", intent=intent or "(empty)")
        # 不再补一句固定话术：reply 空着交给 A 的 /v1/reply 按事实组织
        return "help", {}, reply

    slots: dict = {}
    if intent == "domain_create":
        name = (out.domainName or "").strip()
        if not name:
            return "help", {}, _ASK_DOMAIN
        slots["name"] = name[:32]
        if out.domainSkill:
            slots["skill"] = out.domainSkill.strip()[:400]

    elif intent == "source_create":
        url = (out.sourceUrl or "").strip()
        name = (out.sourceName or "").strip()
        if not _is_url(url):
            # 只说了「加个量子位」没给链接：不追问，交给 A 联网找地址并校验，
            # 所以这里必须把 name 带上；连名字都没有才轮到追问。
            if not name:
                return "help", {}, _ASK_URL
            slots["name"] = name[:64]
            slots["needsUrl"] = True
        else:
            slots["url"] = url[:512]
            if name:
                slots["name"] = name[:64]
        if out.sourceDomain:
            slots["domain"] = out.sourceDomain.strip()[:32]

    elif intent == "brief_lookup":
        if out.briefDate:
            slots["date"] = out.briefDate.strip()[:10]
        if out.briefKeyword:
            slots["keyword"] = out.briefKeyword.strip()[:40]
        if not slots:
            # 「查一下之前的」——没有可定位的线索，直接给今天的
            return "today", {}, reply or "没给日期或关键词，先给你今天这份。"

    elif intent == "news_check":
        slots["query"] = (out.newsQuery or req.message).strip()[:80]

    return intent, slots, reply or ""


async def run_route(
    settings: Settings, store: PromptStoreService, req: RouteRequest
) -> RouteData:
    system_text = await load_scene(store, SCENE_ROUTE)
    user_text = build_user_block(
        [_render_context(req)], budget_tokens=dynamic_budget(settings)
    )

    profile = with_thinking("route", thinking=req.thinking)
    if req.thinking:
        # 只在开思考时追加，别让常态请求（占绝大多数）多背一段提示词
        system_text = f"{system_text}\n\n{_THINKING_LANGUAGE}"

    # 开思考时换直连适配器：langchain 会把 reasoning_content 丢掉，拿不到推理过程
    # req.model 是前端模型选择器选的那一项；空串回落到部署默认主备
    llm = (
        ReasoningChat(settings, profile, target=req.model)
        if req.thinking
        else build_llm(settings, profile, target=req.model)
    )
    started = time.perf_counter()
    capture: dict[str, Any] = {}
    output, usage, _ = await generate_json(
        llm,
        [SystemMessage(content=system_text), HumanMessage(content=user_text)],
        RouteModelOutput,
        scene=SCENE_ROUTE,
        max_retries=settings.structured_max_retries,
        capture=capture,
    )
    elapsed_ms = int((time.perf_counter() - started) * 1000)

    intent, slots, reply = _apply_rules(req, output)
    record_completion(usage.cached)
    _log.info(
        "route.completed",
        intent=intent,
        slots=list(slots),
        confidence=output.confidence,
        tokens_cached=usage.cached,
        thinking=req.thinking,
        reasoning_chars=len(str(capture.get("reasoning") or "")),
        elapsed_ms=elapsed_ms,
    )

    return RouteData(
        intent=intent,
        reply=reply,
        slots=slots,
        confidence=float(output.confidence or 0.0),
        tokens=usage,
        elapsedMs=elapsed_ms,
        model=llm.model_name,
        reasoning=str(capture.get("reasoning") or ""),
    )


async def run_route_stream(
    settings: Settings, store: PromptStoreService, req: RouteRequest
) -> AsyncIterator[dict[str, Any]]:
    """`/v1/route/stream`：思考过程边生成边下发，JSON 一个字符都不外泄。

    两种模式：
    - `thinking=false`：不起流，直接跑一次普通 route 再发 `result`。开了流却没内容
      可流，只会多一次 SSE 建连；
    - `thinking=true`：上游开思考，`reasoning` 增量直接转发；正文是那段 JSON，
      **攒着不转发**——把半截 JSON 显示给用户是最糟的体验。

    最终 `result` 帧里的 `reasoning` 固定为空串：内容已经逐块发过了，
    再带一遍前端会重复拼接。
    """
    if not req.thinking:
        data = await run_route(settings, store, req)
        yield {"type": "result", "data": data.model_dump()}
        return

    system_text = f"{await load_scene(store, SCENE_ROUTE)}\n\n{_THINKING_LANGUAGE}"
    user_text = build_user_block(
        [_render_context(req)], budget_tokens=dynamic_budget(settings)
    )
    llm = ReasoningChat(
        settings, with_thinking("route", thinking=True), target=req.model
    )

    started = time.perf_counter()
    content: list[str] = []
    usage = TokenUsage()

    async for event in llm.astream(
        [SystemMessage(content=system_text), HumanMessage(content=user_text)]
    ):
        kind = event.get("type")
        if kind == "reasoning":
            yield {"type": "reasoning", "text": event.get("text") or ""}
        elif kind == "content":
            content.append(str(event.get("text") or ""))
        elif kind == "usage":
            usage = usage_from_raw(event.get("data"))

    raw = "".join(content)
    try:
        output = RouteModelOutput.model_validate(parse_json_object(raw))
    except (ValueError, ValidationError) as exc:
        _log.warning("route.stream_invalid_output", error=str(exc)[:200])
        raise StructuredOutputError(
            f"模型输出不是合法的路由 JSON（route/stream）：{str(exc)[:200]}", raw
        ) from exc

    intent, slots, reply = _apply_rules(req, output)
    elapsed_ms = int((time.perf_counter() - started) * 1000)
    record_completion(usage.cached)
    _log.info(
        "route.stream_completed",
        intent=intent,
        slots=list(slots),
        confidence=output.confidence,
        tokens_cached=usage.cached,
        elapsed_ms=elapsed_ms,
    )

    yield {
        "type": "result",
        "data": RouteData(
            intent=intent,
            reply=reply,
            slots=slots,
            confidence=float(output.confidence or 0.0),
            tokens=usage,
            elapsedMs=elapsed_ms,
            model=llm.model_name,
            reasoning="",
        ).model_dump(),
    }
