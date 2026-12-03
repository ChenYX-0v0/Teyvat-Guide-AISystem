"""`/v1/layout` 排版：把成稿转成前端可直接渲染的版式 JSON。

**不调模型**（`ai/02` §5）：分组、排序、常量文案都是确定性的模板工作，
交给规则比交给模型稳定得多，也不花 token。

保留档位的意义：将来想做"自动配色 / 分栏建议"时，只在这里挂一次模型调用，
契约（`LayoutData`）不用改。
"""

from __future__ import annotations

from app.schemas.news import (
    LayoutData,
    LayoutHeader,
    LayoutItem,
    LayoutRequest,
    LayoutSection,
)

FOOTER = "内容由 AI 汇总，事实以原文为准"
FOOTER_SHORT = "内容由 AI 汇总，事实以原文为准（今日短版）"


def run_layout(req: LayoutRequest) -> LayoutData:
    """按 `domain` 分组、组内按 `rank` 升序——顺序即"重要性"，不再二次排序。

    `domainLabels` 由业务服给：B 不维护业务词表（新增栏目不该让 B 发版）。
    """
    grouped: dict[str, list[LayoutItem]] = {}
    for item in sorted(req.items, key=lambda it: it.rank):
        grouped.setdefault(item.domain, []).append(
            LayoutItem(
                rank=item.rank,
                headline=item.headline,
                fact=item.fact,
                why=item.why,
                source=item.source,
            )
        )

    sections = [
        LayoutSection(
            domain=domain,
            label=req.domainLabels.get(domain, domain),
            items=items,
        )
        for domain, items in grouped.items()
    ]

    return LayoutData(
        date=req.date,
        header=LayoutHeader(title=req.title, quote=req.quote),
        sections=sections,
        footer=FOOTER_SHORT if req.shortVersion else FOOTER,
        shortVersion=req.shortVersion,
    )
