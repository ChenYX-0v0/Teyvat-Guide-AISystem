"""服务配置。

pydantic-settings 默认大小写不敏感，字段名直接对应环境变量：
    ai_server_port  <-  AI_SERVER_PORT

口径：本服务是 daily-brief 的**无状态结构化生成器**（`ai/01` §2），
所以这里只有「怎么调模型」和「怎么保护自己」两类配置，没有业务开关。
"""

from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # ---------- 服务 ----------
    ai_server_host: str = "127.0.0.1"
    ai_server_port: int = 8090
    ai_service_key: str = ""
    allow_insecure_dev: bool = False

    # ---------- 日志 ----------
    ai_log_level: str = "INFO"
    ai_log_json: bool = True

    # ---------- 模型（OpenAI 兼容端点）：千问 / DeepSeek 双活 ----------
    # 两套字段完全独立，互不覆盖；主备顺序由 LLM_PRIMARY / LLM_FALLBACK 决定。
    # 缺 key 或地址的那一路会被自动跳过，所以「只配一家」也能跑。
    llm_primary: str = "qianwen"  # qianwen｜deepseek｜off（留空则按 base_url / model 猜）
    llm_fallback: str = "deepseek"  # 主挂掉后切它；留空或 off 关闭容灾

    # 千问（官方 dashscope 或 MaaS 网关，由 base_url 决定）
    qianwen_api_key: str = ""
    qianwen_base_url: str = ""
    qianwen_llm_model: str = ""
    qianwen_search_model: str = ""

    # DeepSeek 官方
    deepseek_api_key: str = ""
    deepseek_base_url: str = "https://api.deepseek.com"
    deepseek_llm_model: str = ""
    deepseek_search_model: str = ""
    # DeepSeek 的服务端工具叫 `deepseek_web_search`（不是 OpenAI 的 `web_search`），
    # 声明对了就能检索；且 `tool_choice` 不允许指向它（指定会 400，由模型自行判断是否搜）。
    deepseek_supports_search: bool = True

    # 单套部署的兜底模型名（各 provider 自己没配 model 时用它）
    llm_model: str = "deepseek-flash"
    # 思考参数风格：auto（自动判断）｜deepseek（thinking{}）｜qwen（enable_thinking）｜none
    llm_provider_style: str = "auto"
    # 思考全开后单站（尤其 compose 的 PM+编辑两步）轻松超过 55s：
    # 上限给足，宁可慢等也不把想了一半的推理掐掉（用户明确不考虑时间成本）
    llm_timeout_seconds: float = 600.0
    llm_max_retries: int = Field(default=1, ge=0, le=2)
    llm_max_concurrency: int = Field(default=64, ge=1)
    """上游并发闸门。

    32 → 64：业务服取料改成「领域 × 细分话题」并发检索后，单是这一步就能铺到 30 路，
    32 会把最后几路排进队尾，白白叠出一轮的等待。
    """

    # 对外暴露的默认档位（健康检查里回显，便于确认部署的是哪套档位）
    llm_default_profile: str = "score"

    # 联网检索（/v1/search）用的模型：留空沿用 LLM_MODEL。
    # auto 会按 provider_style 选：qwen → chat（enable_search），其余 → responses（web_search）。
    search_model: str = ""
    # 检索通道：auto｜chat（Chat Completions + enable_search）
    #   ｜responses（Responses API + web_search）
    # 实测千问 MaaS 兼容端点只认 enable_search，且不回传 search_info，来源只能从正文链接里抽。
    search_backend: str = "auto"
    # enable_search 的检索策略：turbo（快，默认）｜max（召回更多，更贵）
    search_strategy: str = "turbo"
    # 强制检索：不加会被模型「自认为知道」的问题绕过，一句都不搜（sources 为空）
    search_forced: bool = True

    # ---------- 上下文预算 ----------
    # 稳定提示词之外的动态块（候选池 / 待检条目 / 约束）能占多少 token。
    # **0 = 不限制**：试验阶段刻意不截断。之前按预算从文本中间切候选清单，
    # 日志只表现为 `in:43 out:7`，看不出模型其实只读到十几条——吞数据比多花
    # token 严重得多，前者让结论失去意义，后者只是成本。
    # 要重新启用限制就在 .env 里给 `SYSTEM_BUDGET_TOKENS` 设一个正数。
    system_budget_tokens: int = 0

    # ---------- 结构化输出 ----------
    # 模型输出不是合法 JSON / 不过 schema 时内部重试几次（`ai/02` §6 只重试 1 次）
    structured_max_retries: int = Field(default=1, ge=0, le=2)
    # 成稿站「一次自检 + 一次重写」里的重写次数（`ai/02` §3.2）
    compose_max_rewrites: int = Field(default=1, ge=0, le=1)

    # ---------- 告警（P4.4） ----------
    # 进程内评估 + 双通道投递：日志永远有；配了 webhook 再 POST 一份通用 JSON。
    # ⚠️ 覆盖不到"进程整体挂掉"——那种情况进程内发不出任何东西，必须靠外部探针。
    alert_enabled: bool = True
    alert_webhook_url: str = ""
    alert_window_seconds: int = Field(default=300, ge=30, le=86400)
    alert_eval_interval_seconds: int = Field(default=30, ge=5, le=3600)
    alert_cooldown_seconds: int = Field(default=1800, ge=0, le=86400)
    alert_server_error_threshold: int = Field(default=3, ge=1)
    alert_5xx_ratio_threshold: float = Field(default=0.05, ge=0.0, le=1.0)
    alert_min_requests: int = Field(default=20, ge=1)
    alert_cache_min_samples: int = Field(default=20, ge=1)

    # ---------- 提示词来源 ----------
    prompt_store_mode: str = "file"  # file | http
    prompt_store_file: str = "prompts/news.json"
    prompt_store_url: str = ""
    prompt_store_key: str = ""
    prompt_store_timeout_seconds: float = 3.0
    prompt_store_cache_ttl: int = 60

    # ---------- CORS ----------
    cors_origins: str = ""

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    def validate_runtime(self) -> None:
        """启动前自检：配置错误要 fail fast，不要等到线上才发现。"""
        problems: list[str] = []

        if not self.ai_service_key and not self.allow_insecure_dev:
            problems.append(
                "AI_SERVICE_KEY 为空。必须设置独立密钥；"
                "本地临时调试可显式设置 ALLOW_INSECURE_DEV=true。"
            )

        # 双供应商：任意一路配齐就能跑，所以只在「两路都缺」时报错
        qianwen_ready = bool(self.qianwen_api_key and self.qianwen_base_url)
        deepseek_ready = bool(self.deepseek_api_key and self.deepseek_base_url)
        if not (qianwen_ready or deepseek_ready):
            problems.append(
                "千问与 DeepSeek 都没配齐：至少需要一组 "
                "QIANWEN_API_KEY+QIANWEN_BASE_URL 或 DEEPSEEK_API_KEY+DEEPSEEK_BASE_URL。"
            )

        if self.prompt_store_mode == "http" and not self.prompt_store_url:
            problems.append("PROMPT_STORE_MODE=http 时必须提供 PROMPT_STORE_URL。")

        if self.prompt_store_mode not in {"file", "http"}:
            problems.append(
                f"PROMPT_STORE_MODE 非法：{self.prompt_store_mode}（仅支持 file / http）。"
            )

        if self.alert_eval_interval_seconds > self.alert_window_seconds:
            problems.append(
                "告警配置不合理：ALERT_EVAL_INTERVAL_SECONDS 不应大于 ALERT_WINDOW_SECONDS"
                "（否则窗口内只够评估一次）。"
            )

        if problems:
            raise RuntimeError("配置校验未通过：\n  - " + "\n  - ".join(problems))


@lru_cache
def get_settings() -> Settings:
    return Settings()
