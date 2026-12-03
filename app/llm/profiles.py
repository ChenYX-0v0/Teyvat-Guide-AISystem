"""推理档位（profile）：四个任务站各一个档位。

档位是「同一模型的不同参数形态」，不是多模型路由。四站全部输出 JSON，
所以**统一关闭思考模式**：思考模式的输出更容易夹带解释性文字、破坏 JSON 可解析性，
而结构化输出的收益不来自"想得更久"，来自"提示词与校验够硬"。

如果将来实测某站（尤其 `qa`）开思考后 JSON 仍然稳定，再单独把该档位改成
`thinking=True, temperature=None`，不要一次性全开。

    score   领域打分：低温度，短输出
    write   成稿：中温度（要一点语言变化），长输出
    qa      质检：极低温度（判事实不做创作）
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

    @property
    def thinking_param(self) -> dict[str, str]:
        """构造 DeepSeek 的 `thinking` 请求参数。"""
        if not self.thinking:
            return {"type": "disabled"}
        return {"type": "enabled", "reasoning_effort": self.reasoning_effort}


PROFILES: dict[str, Profile] = {
    "score": Profile(
        name="score",
        thinking=False,
        reasoning_effort="none",
        temperature=0.2,
        max_tokens=2048,
        note="领域打分：排序 + 一句关键事实",
    ),
    "write": Profile(
        name="write",
        thinking=False,
        reasoning_effort="none",
        temperature=0.7,
        max_tokens=4096,
        note="成稿：标题 / 金句 / 条目标题与事实",
    ),
    "qa": Profile(
        name="qa",
        thinking=False,
        reasoning_effort="none",
        temperature=0.1,
        max_tokens=2048,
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
