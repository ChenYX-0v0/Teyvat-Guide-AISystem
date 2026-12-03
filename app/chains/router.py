"""`/v1/route` 意图路由：一句话 → 意图 + 槽位。

模型只负责"听懂"，**执行权一律留给业务服**。本模块做三件事：

1. 拼上下文（今天是几号、已有哪些领域、最近几份草稿），让模型能换算日期；
2. 调一次结构化输出；
3. 过一遍确定性规则——这一层不信任模型自述（和 `score` 同一套口径）：

| 规则 | 处置 |
| --- | --- |
| `intent` 不在枚举里 | 降级 `help` |
| `domain_create` 没给 `domainName` | 降级 `help`，reply 改为追问领域名 |
| `source_create` 没给合法 `sourceUrl` | 降级 `help`，reply 改为追问链接 |
| `brief_lookup` 既没日期也没关键词 | 降级 `today`（能直接给今天的稿子） |
| `news_check` 没给 `newsQuery` | 用整句原文兜底 |

为什么宁可降级也不硬跑：意图判错会写错库（比如把"加个源"当成"加个领域"），
而追问一次的成本远低于回滚一条脏数据。
"""

from __future__ import annotations

import time
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from app.chains.assembly import SCENE_ROUTE, build_user_block, dynamic_budget, load_scene
from app.core.logger import get_logger
from app.core.metrics import record_completion
from app.core.settings import Settings
from app.llm.deepseek import build_llm
from app.llm.profiles import with_thinking
from app.llm.structured import generate_json
from app.llm.thinking import ReasoningChat
from app.schemas.router import INTENTS, RouteData, RouteModelOutput, RouteRequest
from app.store.prompt_store import PromptStoreService

_log = get_logger()

_ASK_DOMAIN = "可以，告诉我领域叫什么、想关注什么方面，我来建。"
_ASK_URL = "可以，把这个源的 RSS 链接发我，顺便说一句挂在哪个领域下。"
_ASK_WHAT = (
    "我暂时只会做简报相关的活：抓素材出稿、重新成稿、查历史、"
    "加领域、加信息源、核实现有素材。"
)

# 思考内容要直接给人看，不约束的话常混进整段英文推理
_THINKING_LANGUAGE = (
    "【思考语言】内部推理过程一律使用简体中文，不要出现英文推理段落。"
)


def _render_context(req: RouteRequest) -> str:
    ctx = req.context
    lines = [f"用户这句话：{req.message}"]
    if ctx is None:
        return "\n".join(lines)

    if ctx.today:
        lines.append(f"今天是：{ctx.today}")
    if ctx.domains:
        lines.append(f"已有领域 key：{', '.join(ctx.domains[:20])}")
    if ctx.briefDates:
        lines.append(f"最近草稿日期：{', '.join(ctx.briefDates[:10])}")
    if ctx.articleCount is not None:
        lines.append(f"素材库现有文章数：{ctx.articleCount}")
    return "\n".join(lines)


def _is_url(value: str | None) -> bool:
    return bool(value) and value.strip().lower().startswith(("http://", "https://"))


def _apply_rules(req: RouteRequest, out: RouteModelOutput) -> tuple[str, dict, str]:
    """把模型产出收敛成可执行的 (intent, slots, reply)。"""
    intent = (out.intent or "").strip().lower()
    reply = (out.reply or "").strip()

    if intent not in INTENTS:
        _log.info("route.intent_invalid", intent=intent or "(empty)")
        return "help", {}, reply or _ASK_WHAT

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
        if not _is_url(url):
            return "help", {}, _ASK_URL
        slots["url"] = url[:512]
        if out.sourceName:
            slots["name"] = out.sourceName.strip()[:64]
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
    llm = ReasoningChat(settings, profile) if req.thinking else build_llm(settings, profile)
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
        reply=reply or _ASK_WHAT,
        slots=slots,
        confidence=float(output.confidence or 0.0),
        tokens=usage,
        elapsedMs=elapsed_ms,
        model=llm.model_name,
        reasoning=str(capture.get("reasoning") or ""),
    )
