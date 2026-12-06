"""`/v1/qa` 质检：核对事实与合规，给出**可定位**的问题。

核心约束（`ai/02` §4）——全部由服务端规则强制，不靠提示词自觉：

| 规则 | 处置 |
| --- | --- |
| `severity ∈ {block, warn, info}` | 其他值降级 `info` |
| `block` 必须带 `evidenceId` + `quote` | 缺任一项 ⇒ **降级 `warn`**（防模型随口毙稿） |
| `evidenceId` 必须在请求的 `evidenceCandidates` 内 | 编造 ⇒ 降级 `warn` |
| `quote` 必须逐字出现在该证据段落里 | 不逐字 ⇒ 降级 `warn` |
| 文风类问题 | 只能 `info` |
| 一条最多 3 个 issue | 超出丢弃（防输出膨胀） |

降级时记 `downgradedFrom`，业务服与后台能据此看出"模型多想毙稿"。
"""

from __future__ import annotations

import time

from langchain_core.messages import HumanMessage, SystemMessage

from app.chains.assembly import SCENE_QA, build_user_block, dynamic_budget, load_scene
from app.core.logger import get_logger
from app.core.metrics import record_completion
from app.core.settings import Settings
from app.llm.profiles import get_profile
from app.llm.structured import generate_json
from app.llm.thinking import build_reasoning_llm
from app.schemas.news import QaData, QaIssue, QaModelOutput, QaRequest
from app.store.prompt_store import PromptStoreService

_log = get_logger()

MAX_ISSUES_PER_ITEM = 3
_VALID_SEVERITY = {"block", "warn", "info"}
# 文风类问题只配 info：B 不判"写得好不好"，那是人的事
_STYLE_KINDS = {"style", "tone", "wording", "voice", "文风", "语气"}
# 重复内容类：上限 warn，见 _apply_rules 里的说明
_DUPLICATE_KINDS = {"duplicate", "dup", "repeat", "重复"}



def _render_items(req: QaRequest) -> str:
    blocks: list[str] = []
    for item in req.items:
        evidence_lines = "\n".join(
            f"    [{evidence.evidenceId}] {evidence.text[:500]}"
            for evidence in item.evidenceCandidates
        )
        blocks.append(
            f"- itemRank={item.itemRank}\n"
            f"  标题：{item.headline}\n"
            f"  事实：{item.fact}\n"
            f"  证据：\n{evidence_lines or '    （无证据）'}"
        )
    return "\n".join(blocks)


def _apply_rules(req: QaRequest, output: QaModelOutput) -> list[QaIssue]:
    evidence_by_rank = {
        item.itemRank: {evidence.evidenceId: evidence.text for evidence in item.evidenceCandidates}
        for item in req.items
    }
    counts: dict[int, int] = {}
    issues: list[QaIssue] = []

    for raw in output.issues:
        if raw.itemRank is None or raw.itemRank not in evidence_by_rank:
            continue  # 定位不到条目，丢弃
        message = (raw.message or "").strip()
        if not message:
            continue
        if counts.get(raw.itemRank, 0) >= MAX_ISSUES_PER_ITEM:
            continue

        kind = (raw.kind or "fact").strip()[:32]
        severity = (raw.severity or "info").strip().lower()
        if severity not in _VALID_SEVERITY:
            severity = "info"
        if kind in _STYLE_KINDS:
            severity = "info"
        if kind in _DUPLICATE_KINDS:
            # 去重只判 warn：删哪一条是编排与人的决定。
            # 而且 B 看不到别的条目的 evidenceCandidates，无从满足 block 的逐字取证要求。
            severity = "warn" if severity == "block" else severity

        evidence_id = (raw.evidenceId or "").strip() or None
        quote = (raw.quote or "").strip() or None
        downgraded_from: str | None = None

        if severity == "block":
            candidates = evidence_by_rank[raw.itemRank]
            valid_evidence = evidence_id is not None and evidence_id in candidates
            valid_quote = quote is not None and valid_evidence and quote in candidates[evidence_id]
            if not (valid_evidence and valid_quote):
                # 无证据的 block 一律降级：判"能不能发"必须立得住
                severity = "warn"
                downgraded_from = "block"

        issues.append(
            QaIssue(
                itemRank=raw.itemRank,
                severity=severity,
                kind=kind,
                message=message[:300],
                evidenceId=evidence_id,
                quote=quote[:300] if quote else None,
                downgradedFrom=downgraded_from,
            )
        )
        counts[raw.itemRank] = counts.get(raw.itemRank, 0) + 1

    return issues


async def run_qa(settings: Settings, store: PromptStoreService, req: QaRequest) -> QaData:
    system_text = await load_scene(store, SCENE_QA)
    anchor = f"今天是：{req.date}（时效判断基准）" if req.date else "本次未给出日期，不做时效判定。"
    user_text = build_user_block(
        [
            anchor,
            f"共 {len(req.items)} 条待检。只给出可定位的问题，每条最多 3 条。",
            "【待检条目与证据】\n" + _render_items(req),
        ],
        budget_tokens=dynamic_budget(settings, get_profile("qa")),
    )

    # 判 block 是最需要理由的一步：思考原文要能回放，不能只留一句 message
    llm = build_reasoning_llm(settings, get_profile("qa"), target=req.model)

    capture: dict[str, str] = {}
    started = time.perf_counter()
    output, usage, _ = await generate_json(
        llm,
        [SystemMessage(content=system_text), HumanMessage(content=user_text)],
        QaModelOutput,
        scene=SCENE_QA,
        max_retries=settings.structured_max_retries,
        capture=capture,
    )
    reasoning = capture.get("reasoning", "")
    elapsed_ms = int((time.perf_counter() - started) * 1000)

    issues = _apply_rules(req, output)
    record_completion(usage.cached)
    _log.info(
        "qa.completed",
        items=len(req.items),
        produced=len(output.issues),
        kept=len(issues),
        blocked=sum(1 for issue in issues if issue.severity == "block"),
        downgraded=sum(1 for issue in issues if issue.downgradedFrom),
        tokens_cached=usage.cached,
        reasoning_chars=len(reasoning),
        elapsed_ms=elapsed_ms,
    )

    return QaData(
        issues=issues,
        tokens=usage,
        elapsedMs=elapsed_ms,
        model=llm.model_name,
        reasoning=reasoning,
    )
