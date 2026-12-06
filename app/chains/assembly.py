"""提示词装配：**稳定内容在前、动态内容在后**。

为什么顺序不能反：上游的前缀缓存按 token 前缀匹配，任何位于前缀里的动态内容
（时间戳、日期、随机值、每次不同的候选列表）都会让整段缓存失效，
命中价差约 50 倍（`ai/05` §4）。所以本模块只做一件事——

    ① 场景提示词（稳定，来自 prompt store） → ② 请求级动态块（数据、约束）

动态块超预算时**从后往前截断**，保证稳定的那一段永远完整。

提示词来源不可用时用最小安全兜底并打 ERROR + `persona_fallback` 指标
（告警规则 `prompt_source_fallback` 据此触发，见 `core/alerting.py`）。
"""

from __future__ import annotations

from app.core.logger import get_logger
from app.core.metrics import record_persona_fallback
from app.core.settings import Settings
from app.core.tokens import estimate_text_tokens, truncate_to_token_budget
from app.store.base import PromptRow
from app.store.prompt_store import PromptStoreService

_log = get_logger()

# 场景 key 与 `prompts/news.json` 的键一致
SCENE_SCORE = "score"
SCENE_COMPOSE_PM = "compose.pm"
SCENE_COMPOSE_EDITOR = "compose.editor"
SCENE_QA = "qa"
SCENE_ROUTE = "route"
SCENE_REPLY = "reply"

# 提示词完全取不到时的兜底：不追求好用，只保证"不带病裸奔"。
_MINIMAL_FALLBACK = (
    "你是一个新闻编辑助手。只按输入材料作答，不编造事实与数字。"
    "输出必须是单个 JSON 对象，不要 Markdown、不要解释文字。"
)


async def load_scene(store: PromptStoreService, scene: str) -> str:
    """读取一个场景的稳定提示词；缺失则返回兜底文本并记指标。"""
    rows: dict[str, PromptRow] = await store.get_many([scene])
    row = rows.get(scene)
    if row and row.content.strip():
        return row.content.strip()

    _log.error("prompt.scene_missing_using_fallback", scene=scene)
    record_persona_fallback()  # 告警项：提示词来源故障
    return _MINIMAL_FALLBACK


def build_user_block(parts: list[str], *, budget_tokens: int) -> str:
    """把动态块按优先级拼成一条 user 内容。

    `budget_tokens <= 0` 表示**不限制**：原样全量拼上去。
    试验阶段刻意默认不限制——之前按预算截断会把候选清单从**文本中间**切掉，
    日志里只留 `in:43 out:7` 这种看不懂的数字，实际是模型只读到十几条。
    吞数据比多花 token 严重得多：前者让结论失去意义，后者只是成本。
    """
    if budget_tokens <= 0:
        return "\n\n".join(text for text in parts if text)
    accepted: list[str] = []
    remaining = budget_tokens

    for text in parts:
        if not text:
            continue
        if remaining <= 0:
            _log.warning("prompt.dynamic_block_dropped", reason="token budget exhausted")
            break
        cost = estimate_text_tokens(text)
        if cost > remaining:
            text = truncate_to_token_budget(text, remaining)
            cost = estimate_text_tokens(text)
        accepted.append(text)
        remaining -= cost

    return "\n\n".join(accepted)


def dynamic_budget(settings: Settings, profile: object | None = None) -> int:
    """动态块可用的 token 预算。

    档位自带 `dynamic_tokens` 时优先用它（打分/成稿这类重货场景需要远大于全局的值），
    否则回落到 `SYSTEM_BUDGET_TOKENS`。
    """
    per_profile = getattr(profile, "dynamic_tokens", 0) or 0
    if per_profile > 0:
        return per_profile
    return max(0, settings.system_budget_tokens)
