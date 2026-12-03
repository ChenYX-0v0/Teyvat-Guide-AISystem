"""`/v1/compose` 成稿：**先定约束，再按约束写**（`ai/02` §3）。

两步都算一次请求，对业务服只暴露一个接口：

    ① compose.pm      产出 {quota, style} —— 显式、可校验的硬约束
    ② compose.editor  按 style 写 {title, quote, items[]}

为什么要拆：约束一旦显式化，业务服就能用同一份约束做**确定性校验**（`rules.py`），
不必相信模型说"我遵守了"。

字数不达标（§3.2）：B 只做**一次自检 + 一次重写**；仍超限就**原样返回**并标
`violations[]`，由业务服决定保留哪一版。「按 rank 截断总字数」是业务规则，B 不做。
"""

from __future__ import annotations

import time
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from app.chains.assembly import (
    SCENE_COMPOSE_EDITOR,
    SCENE_COMPOSE_PM,
    build_user_block,
    dynamic_budget,
    load_scene,
)
from app.core.logger import get_logger
from app.core.metrics import record_completion
from app.core.settings import Settings
from app.llm.deepseek import build_llm
from app.llm.profiles import get_profile
from app.llm.structured import generate_json
from app.schemas.news import (
    ComposeCandidate,
    ComposeData,
    ComposeEditorOutput,
    ComposeItem,
    ComposePmOutput,
    ComposeRequest,
    ComposeStyle,
    TokenUsage,
)
from app.store.prompt_store import PromptStoreService

_log = get_logger()


def _merge_usage(left: TokenUsage, right: TokenUsage) -> TokenUsage:
    """两步（以及可能的重写）的用量相加：业务服看到的是这次请求的总成本。"""
    return TokenUsage(
        input=left.input + right.input,
        output=left.output + right.output,
        total=left.total + right.total,
        cached=left.cached + right.cached,
        reasoning=left.reasoning + right.reasoning,
    )


def _pick_int(raw: dict[str, Any], key: str, fallback: int, low: int, high: int) -> int:
    try:
        value = int(raw.get(key, fallback))
    except (TypeError, ValueError):
        return fallback
    return max(low, min(high, value))


def _build_style(raw: dict[str, Any]) -> ComposeStyle:
    """把 PM 的自由输出收敛成合法约束；缺失/越界一律回落默认值，不因此失败。"""
    return ComposeStyle(
        maxHeadlineChars=_pick_int(raw, "maxHeadlineChars", 45, 8, 120),
        maxFactChars=_pick_int(raw, "maxFactChars", 120, 20, 400),
        maxWhyChars=_pick_int(raw, "maxWhyChars", 60, 10, 200),
        mustContainNumber=bool(raw.get("mustContainNumber", True)),
        tone=str(raw.get("tone") or "neutral")[:32],
        totalCharsBudget=_pick_int(raw, "totalCharsBudget", 640, 120, 2000),
    )


def _render_candidates(candidates: list[ComposeCandidate]) -> str:
    lines: list[str] = []
    for item in candidates:
        lines.append(
            f"- articleId={item.articleId} | domain={item.domain} | score={item.score}"
            f" | source={item.source or '未知'}\n"
            f"  标题：{item.title}\n"
            f"  关键事实：{item.keyFact}"
        )
    return "\n".join(lines)


def _resolve_quota(req: ComposeRequest, pm_quota: int | None) -> int:
    if pm_quota and 1 <= pm_quota <= 60:
        return pm_quota
    planned = sum(count for count in req.profile.domains.values() if count > 0)
    return max(1, min(60, planned or len(req.candidates)))


def _check_style(item: ComposeItem, style: ComposeStyle) -> list[str]:
    problems: list[str] = []
    if len(item.headline) > style.maxHeadlineChars:
        problems.append(f"headline {len(item.headline)}/{style.maxHeadlineChars}")
    if len(item.fact) > style.maxFactChars:
        problems.append(f"fact {len(item.fact)}/{style.maxFactChars}")
    if item.why and len(item.why) > style.maxWhyChars:
        problems.append(f"why {len(item.why)}/{style.maxWhyChars}")
    if style.mustContainNumber and not any(ch.isdigit() for ch in item.fact):
        problems.append("fact 缺少数字或时间点")
    return problems


def _to_items(
    req: ComposeRequest, output: ComposeEditorOutput, style: ComposeStyle
) -> tuple[list[ComposeItem], list[str]]:
    """模型条目 → 契约条目；编造的 articleId / 空字段直接丢，超限则标 violations。"""
    known = {candidate.articleId: candidate for candidate in req.candidates}
    seen: set[int] = set()
    items: list[ComposeItem] = []
    violations: list[str] = []

    for raw in output.items:
        if raw.articleId is None or raw.articleId not in known or raw.articleId in seen:
            continue
        headline = (raw.headline or "").strip()
        fact = (raw.fact or "").strip()
        if not headline or not fact:
            continue

        candidate = known[raw.articleId]
        item = ComposeItem(
            articleId=candidate.articleId,
            rank=len(items) + 1,
            domain=candidate.domain,
            headline=headline,
            fact=fact,
            why=((raw.why or "").strip() or None) if req.profile.wantWhy else None,
        )
        problems = _check_style(item, style)
        if problems:
            item = item.model_copy(update={"violations": problems})
            violations.append(f"articleId={candidate.articleId}: {', '.join(problems)}")
        items.append(item)
        seen.add(candidate.articleId)

    return items, violations


async def run_compose(
    settings: Settings, store: PromptStoreService, req: ComposeRequest
) -> ComposeData:
    started = time.perf_counter()
    llm = build_llm(settings, get_profile("write"))

    # ---------------- 第 1 步：PM 定约束 ----------------
    pm_system = await load_scene(store, SCENE_COMPOSE_PM)
    pm_user = build_user_block(
        [
            f"日期：{req.date}",
            f"栏目配额：{req.profile.domains}",
            f"密度：{req.profile.density}；口吻：{req.profile.tone}"
            f"；是否要 why：{req.profile.wantWhy}",
            "【候选池】\n" + _render_candidates(req.candidates),
        ],
        budget_tokens=dynamic_budget(settings),
    )
    pm_output, pm_usage, _ = await generate_json(
        llm,
        [SystemMessage(content=pm_system), HumanMessage(content=pm_user)],
        ComposePmOutput,
        scene=SCENE_COMPOSE_PM,
        max_retries=settings.structured_max_retries,
    )
    style = _build_style(pm_output.style or {})
    quota = _resolve_quota(req, pm_output.quota)

    # ---------------- 第 2 步：编辑按约束成稿 ----------------
    selected = sorted(req.candidates, key=lambda item: item.score, reverse=True)[:quota]
    editor_system = await load_scene(store, SCENE_COMPOSE_EDITOR)
    editor_user = build_user_block(
        [
            f"日期：{req.date}；条数上限 {quota}；要写 why={req.profile.wantWhy}",
            (
                "【硬约束】"
                f"headline≤{style.maxHeadlineChars} 字；fact≤{style.maxFactChars} 字；"
                f"why≤{style.maxWhyChars} 字；fact 必须含数字/时间点={style.mustContainNumber}；"
                f"总字数预算 {style.totalCharsBudget}；口吻 {style.tone}"
            ),
            "【候选池（已按分数降序）】\n" + _render_candidates(selected),
        ],
        budget_tokens=dynamic_budget(settings),
    )
    messages = [SystemMessage(content=editor_system), HumanMessage(content=editor_user)]
    editor_output, editor_usage, raw_text = await generate_json(
        llm,
        messages,
        ComposeEditorOutput,
        scene=SCENE_COMPOSE_EDITOR,
        max_retries=settings.structured_max_retries,
    )
    items, violations = _to_items(req, editor_output, style)
    rewrites = 0

    # ---------------- 一次性自检重写（§3.2） ----------------
    if violations and settings.compose_max_rewrites > 0:
        fix_prompt = (
            "上一版有以下条目超出约束："
            + "；".join(violations)
            + "。请只输出修正后的完整 JSON（结构不变），其余条目保持不变。"
        )
        retry_output, retry_usage, _ = await generate_json(
            llm,
            [*messages, AIMessage(content=raw_text[:4000]), HumanMessage(content=fix_prompt)],
            ComposeEditorOutput,
            scene=SCENE_COMPOSE_EDITOR,
            max_retries=0,  # 重写本身不再重试，避免把 58s 预算吃穿
        )
        rewrites = 1
        editor_usage = _merge_usage(editor_usage, retry_usage)
        retry_items, retry_violations = _to_items(req, retry_output, style)
        # 只有更接近合规才采纳；绝不用更差的一版覆盖原稿
        if len(retry_violations) < len(violations):
            items, violations = retry_items, retry_violations
            editor_output = retry_output

    elapsed_ms = int((time.perf_counter() - started) * 1000)
    usage = _merge_usage(pm_usage, editor_usage)
    record_completion(usage.cached)

    title = (editor_output.title or "").strip() or f"{req.date} 每日新闻"
    _log.info(
        "compose.completed",
        quota=quota,
        items=len(items),
        violations=len(violations),
        rewrites=rewrites,
        tokens_cached=usage.cached,
        elapsed_ms=elapsed_ms,
    )

    return ComposeData(
        title=title,
        quote=(editor_output.quote or "").strip() or None,
        items=items,
        constraints=style,
        rewrites=rewrites,
        violations=violations,
        tokens=usage,
        elapsedMs=elapsed_ms,
        model=llm.model_name,
    )
