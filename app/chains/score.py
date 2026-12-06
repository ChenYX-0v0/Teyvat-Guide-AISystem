"""`/v1/score` 领域打分：在一个领域内排序，产出候选。

**不改写标题、不写正文**——那两件事属成稿站（`/v1/compose`）。
模型只负责"哪几条重要、一句话关键事实"，其余全部由规则兜（`ai/02` §2 校验表）：

| 规则 | 处置 |
| --- | --- |
| `score` 越界 / 缺失 | 丢弃该条 |
| `articleId` 不在请求里 | 丢弃（模型编造的 id 不能进候选池） |
| 同一条 `keyFact` 近似重复 | 只留分数最高者 |
| `candidates` 超过 `poolSize` | 截断（不算失败） |

被规则丢掉的部分进 `droppedByRule`，业务服可以据此发现提示词退化。
"""

from __future__ import annotations

import re
import time
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from app.chains.assembly import SCENE_SCORE, build_user_block, dynamic_budget, load_scene
from app.core.logger import get_logger
from app.core.metrics import record_completion
from app.core.settings import Settings
from app.llm.profiles import get_profile
from app.llm.structured import generate_json
from app.llm.thinking import build_reasoning_llm
from app.schemas.news import (
    DroppedItem,
    ScoreCandidate,
    ScoreData,
    ScoreModelOutput,
    ScoreRequest,
    normalize_key,
)
from app.store.prompt_store import PromptStoreService
from app.textnorm import acceptable_cn_title

_log = get_logger()

_DUPLICATE_REASON = "与同事件条目重复，保留高分者"


def _render_articles(req: ScoreRequest) -> str:
    lines: list[str] = []
    for article in req.articles:
        weight = "默认" if article.weight is None else article.weight
        lines.append(
            f"- articleId={article.articleId} | source={article.source or '未知'}"
            f" | publishedAt={article.publishedAt or '未知'} | weight={weight}\n"
            f"  标题：{article.title}\n"
            f"  摘要：{(article.excerpt or '（无摘要）')[:900]}"
        )
    return "\n".join(lines)


# 空话收尾：这些词出现而句中没有数字/日期，基本等于「某产品更新了」，不是新闻
_VAGUE_TAIL = (
    "盘点", "整理", "汇总", "一览", "懒人包", "发布声明", "发表声明", "联合声明",
    "公布详情", "列出", "称其", "受关注", "引发热议", "更新时间", "版本更新",
    "更新内容", "详细介绍", "更多内容",
)
_HAS_NUMBER = re.compile(r"\d")
# 年份不算实质数字：「盘点2026年度高分评测」里的 2026 只是标题的一部分，
# 没有回答「变了什么」。剔掉年份再判有没有硬信息，否则空话能靠一个年份蒙混过关。
_YEAR = re.compile(r"(?:19|20)\d{2}")


def _is_vague(key_fact: str) -> bool:
    """无数字 + 空话词 = 不是一条能独立看懂的新闻。

    刻意要求**两个条件同时成立**才判：有具体日期或数值的更新（如「12月2日上线新玩法模式」）
    属于能自解释的新闻，不误伤。
    """
    if _HAS_NUMBER.search(_YEAR.sub("", key_fact)):
        return False
    return any(word in key_fact for word in _VAGUE_TAIL)

def _apply_rules(
    req: ScoreRequest, output: ScoreModelOutput
) -> tuple[list[ScoreCandidate], list[DroppedItem]]:

    """把模型产出过一遍确定性规则——这一层不信任任何模型自述。"""
    known_ids = {article.articleId for article in req.articles}
    dropped: list[DroppedItem] = []
    by_key: dict[str, ScoreCandidate] = {}

    for raw in output.candidates:
        if raw.articleId is None:
            continue  # 连 id 都没有，无从定位，静默丢弃
        if raw.articleId not in known_ids:
            dropped.append(
                DroppedItem(articleId=int(raw.articleId), reason="articleId 不在请求内")
            )
            continue
        if raw.score is None or not 0 <= raw.score <= 100:
            dropped.append(
                DroppedItem(articleId=int(raw.articleId), reason=f"score 越界：{raw.score}")
            )
            continue

        key_fact = (raw.keyFact or "").strip()
        title_cn = (raw.titleCn or "").strip()[:120]
        if not key_fact:
            dropped.append(DroppedItem(articleId=int(raw.articleId), reason="keyFact 为空"))
            continue
        if _is_vague(key_fact):
            # 模型自己判到 70 分也不算数：一句话讲不出「具体变了什么」就不是新闻
            dropped.append(
                DroppedItem(
                    articleId=int(raw.articleId),
                    reason="keyFact 无数字且为空话收尾（未达一句话自解释门槛）",
                )
            )
            continue


        candidate = ScoreCandidate(
            articleId=int(raw.articleId),
            score=int(round(raw.score)),
            keyFact=key_fact[:200],
            # 简体中文标题：模型交回繁体或整句英文时置空，让业务服回退到 keyFact 展示，
            # 而不是把「VALORANT Patch Notes 13.11」这种原文标题推到界面上。
            titleCn=(title_cn if acceptable_cn_title(title_cn) else ""),
            reason=(raw.reason or "").strip()[:200] or None,
            region=_normalize_region(raw.region),
        )

        key = normalize_key(key_fact)
        existing = by_key.get(key)
        if existing is None:
            by_key[key] = candidate
        elif candidate.score > existing.score:
            dropped.append(DroppedItem(articleId=existing.articleId, reason=_DUPLICATE_REASON))
            by_key[key] = candidate
        else:
            dropped.append(DroppedItem(articleId=candidate.articleId, reason=_DUPLICATE_REASON))

    candidates = sorted(by_key.values(), key=lambda item: item.score, reverse=True)[: req.poolSize]
    if len(by_key) > req.poolSize:
        _log.info("score.truncated", kept=len(candidates), produced=len(by_key), pool=req.poolSize)
    return candidates, dropped


_REGION_LABEL = {"cn": "中国大陆", "global": "海外"}


def _normalize_region(raw: Any) -> str:
    """地域标注只认两个值；模型给了别的（如 `china`、`美国`）一律视为「判断不了」。"""
    value = str(raw or "").strip().lower()
    return value if value in _REGION_LABEL else ""


async def run_score(settings: Settings, store: PromptStoreService, req: ScoreRequest) -> ScoreData:
    system_text = await load_scene(store, SCENE_SCORE)
    # 时间参照系必须显式声明：这里原本只有一行「日期：xxx」，模型把它当成这份稿的
    # 元信息而不是「现在」，于是看到「3月20日报名」也不知道那已经过去了 9 个月。
    # 刻意放进动态块（head）而不是系统提示词——写进稳定段会打散整段前缀缓存。
    head = (
        f"领域：{req.domain}\n"
        f"今天是：{req.date}（时效判断基准）\n"
        f"本领域最多产出：{req.poolSize} 条"
    )
    if req.region in _REGION_LABEL:
        # 地域是明确指令，不是权重提示：优先该地域来源，并要求逐条标注
        label = _REGION_LABEL[req.region]
        head += (
            f"\n本次地域口径：{label}。与 {label} 相关的条目大幅提分，"
            f"{'海外' if req.region == 'cn' else '中国大陆'}来源明显降权。"
            "\n每条候选输出 region 字段：`cn`（中国大陆）或 `global`（海外），按来源与内容判断。"
        )
    standard = req.domainStandard.strip()
    if standard:
        # 领域预设里长期稳定的选稿标准（业务服维护，此前从未传到 B）
        label = req.domainLabel.strip() or req.domain
        head += (
            f"\n【{label}领域 · 选稿标准】{standard}"
            "\n这是该领域的长期判据，与下面的临时关注点同时生效；两者冲突时"
            "**以选稿标准为准**（临时关注点只调权重，不得推翻标准里的信源优先级）。"
        )
    if req.focus.strip():
        # 用户在出稿前填的关注点：只调权重，不改条数与格式
        head += (
            f"\n本次特别关注：{req.focus.strip()}"
            "\n（与这句相关的条目提升分数，明显无关的降权；仍按原有格式与条数输出）"
        )

    user_text = build_user_block(
        [
            head,
            "【候选文章】\n" + _render_articles(req),
        ],
        budget_tokens=dynamic_budget(settings, get_profile("score")),
    )

    # 要思考原文：langchain 会把 reasoning_content 丢掉，这里必须走 ReasoningChat
    llm = build_reasoning_llm(settings, get_profile("score"), target=req.model)
    capture: dict[str, str] = {}
    started = time.perf_counter()
    output, usage, _ = await generate_json(
        llm,
        [SystemMessage(content=system_text), HumanMessage(content=user_text)],
        ScoreModelOutput,
        scene=SCENE_SCORE,
        max_retries=settings.structured_max_retries,
        capture=capture,
    )
    reasoning = capture.get("reasoning", "")
    elapsed_ms = int((time.perf_counter() - started) * 1000)

    candidates, dropped_by_rule = _apply_rules(req, output)
    record_completion(usage.cached)
    _log.info(
        "score.completed",
        domain=req.domain,
        produced=len(output.candidates),
        kept=len(candidates),
        dropped=len(dropped_by_rule),
        tokens_cached=usage.cached,
        reasoning_chars=len(reasoning),
        elapsed_ms=elapsed_ms,
    )

    dropped = [
        DroppedItem(articleId=int(item.articleId), reason=(item.reason or "")[:120])
        for item in output.dropped
        if item.articleId is not None
    ]

    return ScoreData(
        domain=req.domain,
        candidates=candidates,
        dropped=dropped,
        droppedByRule=dropped_by_rule,
        tokens=usage,
        elapsedMs=elapsed_ms,
        model=llm.model_name,
        reasoning=reasoning,
    )
