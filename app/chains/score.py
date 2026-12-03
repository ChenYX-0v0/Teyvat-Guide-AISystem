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

import time

from langchain_core.messages import HumanMessage, SystemMessage

from app.chains.assembly import SCENE_SCORE, build_user_block, dynamic_budget, load_scene
from app.core.logger import get_logger
from app.core.metrics import record_completion
from app.core.settings import Settings
from app.llm.deepseek import build_llm
from app.llm.profiles import get_profile
from app.llm.structured import generate_json
from app.schemas.news import (
    DroppedItem,
    ScoreCandidate,
    ScoreData,
    ScoreModelOutput,
    ScoreRequest,
    normalize_key,
)
from app.store.prompt_store import PromptStoreService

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
            f"  摘要：{(article.excerpt or '（无摘要）')[:400]}"
        )
    return "\n".join(lines)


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
        if not key_fact:
            dropped.append(DroppedItem(articleId=int(raw.articleId), reason="keyFact 为空"))
            continue

        candidate = ScoreCandidate(
            articleId=int(raw.articleId),
            score=int(round(raw.score)),
            keyFact=key_fact[:200],
            reason=(raw.reason or "").strip()[:200] or None,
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


async def run_score(settings: Settings, store: PromptStoreService, req: ScoreRequest) -> ScoreData:
    system_text = await load_scene(store, SCENE_SCORE)
    user_text = build_user_block(
        [
            f"领域：{req.domain}\n日期：{req.date}\n本领域最多产出：{req.poolSize} 条",
            "【候选文章】\n" + _render_articles(req),
        ],
        budget_tokens=dynamic_budget(settings),
    )

    llm = build_llm(settings, get_profile("score"))
    started = time.perf_counter()
    output, usage, _ = await generate_json(
        llm,
        [SystemMessage(content=system_text), HumanMessage(content=user_text)],
        ScoreModelOutput,
        scene=SCENE_SCORE,
        max_retries=settings.structured_max_retries,
    )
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
    )
