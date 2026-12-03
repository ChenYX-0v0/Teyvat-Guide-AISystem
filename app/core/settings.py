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

    # ---------- 模型（OpenAI 兼容端点） ----------
    # 变量名沿用 DEEPSEEK_* 是为了不破坏旧部署；换供应商只改 base_url / model / provider_style。
    deepseek_api_key: str = ""
    deepseek_base_url: str = "https://api.deepseek.com"
    llm_model: str = "deepseek-flash"
    # 思考参数风格：auto（自动判断）｜deepseek（thinking{}）｜qwen（enable_thinking）｜none
    llm_provider_style: str = "auto"
    llm_timeout_seconds: float = 55.0
    llm_max_retries: int = Field(default=1, ge=0, le=2)
    llm_max_concurrency: int = Field(default=32, ge=1)
    # 对外暴露的默认档位（健康检查里回显，便于确认部署的是哪套档位）
    llm_default_profile: str = "score"
    # 联网检索（/v1/search）用的模型：留空沿用 LLM_MODEL。
    # 必须是支持 Responses API + web_search 的模型（Qwen3.8 系列 / deepseek-v4 系列等）。
    search_model: str = ""

    # ---------- 上下文预算 ----------
    # 稳定提示词之外的动态块（候选池 / 待检条目 / 约束）能占多少 token。
    # 稳定段永远优先，动态块超预算时从后往前截断（见 chains/assembly.py）。
    system_budget_tokens: int = 12000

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

        if not self.deepseek_api_key:
            problems.append("DEEPSEEK_API_KEY 为空，无法调用上游模型。")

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
