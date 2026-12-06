"""供应商解析：把 settings 里千问 / DeepSeek 两套端点收敛成一条「主 → 备」链。

为什么要这个文件
----------------
两家的差异不止 base_url：
- 千问（DashScope 兼容模式 / MaaS 网关）：思考参数是 `enable_thinking`，且**支持**
  Responses API + `web_search`；
- DeepSeek 官方：思考参数是 `thinking{}`，`/responses` 能通但**不执行 web_search**
  （实测 `web_search_call=0`、`x_tools=null`，模型直接凭记忆答）。

所以「一个挂了换另一个」不能只是改 base_url —— 换过去之后，该能力支不支持得先知道。
`Provider` 把这个事实显式带出来，调用方按能力取链（见 `build_chain(..., for_search=True)`）。

命名口径
--------
`qianwen` 指千问那套（可能是官方 dashscope，也可能是 MaaS 网关，由 base_url 决定）；
`deepseek` 指 DeepSeek 官方。两边字段完全独立，互不覆盖 —— 早期的「折叠」写法
（填了千问就覆盖 deepseek_*）会让双活根本没处放，已移除。
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from app.core.settings import Settings

# 停用某一路时的取值：LLM_PRIMARY=off 也行
DISABLED = {"", "none", "off", "disabled", "null"}


@dataclass(frozen=True, slots=True)
class Provider:
    """一路可用的上游端点。`style` 决定思考参数形态，`supports_search` 决定能否做检索。"""

    name: str  # qianwen | deepseek
    base_url: str
    api_key: str
    model: str
    style: str  # qwen | deepseek
    supports_search: bool
    search_model: str = ""
    # 检索工具名两家不同：千问（DashScope/OpenAI 兼容）是 `web_search`，
    # DeepSeek 是 `deepseek_web_search`。发错名字不会报错，只会被静默忽略，
    # 返回一个「没搜过、来源为空」的 200 —— 实测踩过这个坑。
    search_tool: str = "web_search"

    def model_for_search(self) -> str:
        return self.search_model or self.model


def _qianwen(settings: Settings) -> Provider | None:
    if not (settings.qianwen_api_key and settings.qianwen_base_url):
        return None
    model = settings.qianwen_llm_model or settings.llm_model
    if not model:
        return None
    return Provider(
        name="qianwen",
        base_url=settings.qianwen_base_url.rstrip("/"),
        api_key=settings.qianwen_api_key,
        model=model,
        style="qwen",
        supports_search=True,
        search_model=settings.qianwen_search_model,
    )


def _deepseek(settings: Settings) -> Provider | None:
    if not (settings.deepseek_api_key and settings.deepseek_base_url):
        return None
    model = settings.deepseek_llm_model or settings.llm_model
    if not model:
        return None
    return Provider(
        name="deepseek",
        base_url=settings.deepseek_base_url.rstrip("/"),
        api_key=settings.deepseek_api_key,
        model=model,
        style="deepseek",
        supports_search=settings.deepseek_supports_search,
        search_model=settings.deepseek_search_model,
        search_tool="deepseek_web_search",
    )


_BUILDERS = {"qianwen": _qianwen, "deepseek": _deepseek}


def _guess_primary(settings: Settings) -> str:
    """`LLM_PRIMARY` 留空时按 base_url / model 猜，兼容只配了一套的旧部署。"""
    host = (settings.deepseek_base_url or "").lower()
    model = (settings.llm_model or "").lower()
    if any(key in host for key in ("dashscope", "qianwen", "maas")) or model.startswith("qwen"):
        return "qianwen"
    return "deepseek"


def parse_target(target: str) -> tuple[str, str]:
    """把前端选中的 `provider:model` 拆开；只给 provider 名时模型部分为空。

    为什么带 provider 前缀：同一个模型名可能在两家都存在（`deepseek-v4-pro`
    官方有、千问网关也有），只凭模型名无法决定用谁的 key 和 base_url。
    """
    raw = (target or "").strip()
    if not raw:
        return "", ""
    if ":" in raw:
        name, model = raw.split(":", 1)
        name = name.strip().lower()
        return (name if name in _BUILDERS else "", model.strip())
    low = raw.lower()
    return (low, "") if low in _BUILDERS else ("", "")


def build_chain(
    settings: Settings, *, for_search: bool = False, prefer: str = ""
) -> list[Provider]:
    """按「主 → 备」顺序返回可用端点；缺 key / 被停用的直接跳过。

    `prefer` 是用户本次显式选的 `provider:model`：把它提到队首并替换模型名，
    其余端点仍留在后面当容灾 —— 用户选了某一家，不代表那家挂了就整个失败。

    `for_search=True` 会剔掉不执行检索的那一路 —— 检索必须真搜，
    拿一个只会凭记忆作答的端点当主，返回的 `sources` 永远是空的。
    """
    primary = (settings.llm_primary or "").strip().lower()
    if primary in DISABLED or not primary:
        primary = _guess_primary(settings)
    fallback = (settings.llm_fallback or "").strip().lower()

    order: list[str] = []
    for name in (primary, fallback):
        if name and name not in DISABLED and name in _BUILDERS and name not in order:
            order.append(name)
    # 兜底：主备都没配名字时，把两家里「有凭据的」都放进去
    if not order:
        order = ["qianwen", "deepseek"]

    target_name, target_model = parse_target(prefer)
    if target_name:
        order = [target_name, *(n for n in order if n != target_name)]

    chain: list[Provider] = []
    for name in order:
        provider = _BUILDERS[name](settings)
        if provider is None:
            continue
        if target_name and name == target_name and target_model:
            provider = replace(provider, model=target_model)
        if for_search and not provider.supports_search:
            continue
        chain.append(provider)
    return chain


def require_chain(
    settings: Settings, *, for_search: bool = False, prefer: str = ""
) -> list[Provider]:
    """配置全错时 fail fast，别等发请求才炸。"""
    chain = build_chain(settings, for_search=for_search, prefer=prefer)
    if chain:
        return chain
    what = "联网检索" if for_search else "模型调用"
    raise RuntimeError(
        f"没有可用的{what}端点：请检查 QIANWEN_API_KEY/QIANWEN_BASE_URL "
        f"或 DEEPSEEK_API_KEY/DEEPSEEK_BASE_URL"
    )
