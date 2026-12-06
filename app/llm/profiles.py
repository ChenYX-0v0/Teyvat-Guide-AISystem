"""推理档位（profile）：四个任务站各一个档位。

档位是「同一模型的不同参数形态」，不是多模型路由。

**出稿链全站开思考**（score / write / qa）：选稿、写稿、判事实都是不能含糊的环节，
多想一会儿换来的排序与措辞质量比那几十秒值钱。用户明确要求「不考虑时间成本」，
所以这里不再按「JSON 稳定性」压思考——稳定性交给 `generate_json` 的校验与纠偏，
提示词只管把任务说清楚。

思考模式下 temperature 无效（`build_llm` / `ReasoningChat` 都会丢弃），故统一置 None，
避免使用者误以为生效。`layout` 当前纯模板不调模型，保留档位只为口径齐全。

    score   领域打分：想清楚再排序
    write   成稿：想清楚约束再落笔
    qa      质检：想清楚证据再判 block
    layout  排版：不调模型，留着档位只为口径齐全
"""

from dataclasses import dataclass, replace


@dataclass(frozen=True)
class Profile:
    name: str
    thinking: bool
    reasoning_effort: str
    temperature: float | None
    max_tokens: int
    note: str
    dynamic_tokens: int = 0
    """动态块（候选清单 / 待检条目）可用的 token 预算；0 = 用全局 `SYSTEM_BUDGET_TOKENS`。

    刻意按档位分开设：打分站一次要吞 80 篇 × 900 字（≈2 万 token），
    成稿站要吞 18 条 × 3000 字（≈1.4 万 token），而路由站只有几百字。
    用同一个全局值，结果就是重货场景被 `build_user_block` **静默截断**，
    日志里只留一条 `prompt.dynamic_block_dropped`，界面上完全看不出来。
    """

    @property
    def thinking_param(self) -> dict[str, str]:
        """构造 DeepSeek 的 `thinking` 请求参数。"""
        if not self.thinking:
            return {"type": "disabled"}
        return {"type": "enabled", "reasoning_effort": self.reasoning_effort}


PROFILES: dict[str, Profile] = {
    "score": Profile(
        name="score",
        thinking=True,
        reasoning_effort="high",
        temperature=None,
        # 思考也算在 completion 里，上限要比「只出 JSON」宽一档，否则推理被截断
        max_tokens=8192,
        note="领域打分：排序 + 一句关键事实",
        dynamic_tokens=0,   # 试验阶段不截断：打分站要看完全部候选
    ),
    "write": Profile(
        name="write",
        thinking=True,
        reasoning_effort="high",
        temperature=None,
        # 15 条稿 + PM 约束 + 可能的一次重写，思考全开需要更大额度
        max_tokens=16384,
        note="成稿：标题 / 金句 / 条目标题与事实",
        dynamic_tokens=0,   # 试验阶段不截断：成稿站要看完全部已选候选
    ),
    "qa": Profile(
        name="qa",
        thinking=True,
        reasoning_effort="high",
        temperature=None,
        max_tokens=8192,
        note="质检：只判事实与合规，不改写",
    ),
    "layout": Profile(
        name="layout",
        thinking=False,
        reasoning_effort="none",
        temperature=0.0,
        max_tokens=1024,
        note="排版：当前纯模板，不调模型",
    ),
    "route": Profile(
        name="route",
        thinking=False,
        reasoning_effort="none",
        temperature=0.1,
        max_tokens=800,
        note="意图路由：判意图 + 抽槽位，输出短 JSON",
    ),
    "reply": Profile(
        name="reply",
        thinking=False,
        reasoning_effort="none",
        # 措辞要一点变化，但事实是给定的：温度太低会变成「找到 2 份」这种电报体
        temperature=0.5,
        max_tokens=400,
        note="对话措辞：把执行结果说成一句人话",
    ),
}

DEFAULT_PROFILE = "score"


def get_profile(name: str | None) -> Profile:
    if not name:
        return PROFILES[DEFAULT_PROFILE]
    return PROFILES.get(name, PROFILES[DEFAULT_PROFILE])


def with_thinking(name: str | None, *, thinking: bool, effort: str = "medium") -> Profile:
    """按单次请求覆盖思考开关。

    返回新对象而不是改 `PROFILES`：那张表是所有请求共享的，改一次会影响后续每一句。
    默认档位仍是关思考——开思考是用户在当前这一句上显式点的，不是常态。
    """
    base = get_profile(name)
    if thinking == base.thinking:
        return base
    return replace(
        base,
        thinking=thinking,
        reasoning_effort=effort if thinking else "none",
    )
