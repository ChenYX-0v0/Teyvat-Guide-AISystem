# Teyvat AI · 每日新闻 AI 生成服务

为 `daily-brief`（业务服 A）提供打分、成稿、质检、排版、意图路由、对话措辞与联网检索的
**独立 AI 服务**。结构化 JSON 进、结构化 JSON 出；不碰业务库、不存会话、不抓网页。

- **形态**：FastAPI + LangChain（OpenAI 兼容端点），监听 `127.0.0.1:8090`，无状态可水平复制
- **入口**：`/v1` 下 9 个任务接口 + `/health`、`/metrics`
- **供应商**：千问为主、DeepSeek 备用，一家不可用自动切另一家
- **质量策略**：模型输出一律过代码规则兜底，不依赖提示词自觉
- **实测**：`pytest` 62 passed、`ruff check` 全绿（2026-12-06）

## 1. 它解决什么问题

业务服 A 每天要处理几十条新闻：打分排序、选题成稿、事实质检、版式排版，另外还要支持
对话和联网核实。这些判断都离不开模型，但 A 不该持有任何模型密钥，也不该被模型的不稳定
输出拖垮。

于是把它们收进这个服务，A 只发一次 HTTP 请求，拿回可校验的 JSON：

- **密钥只在一边**：模型密钥只在本服务，A 侧只持有 `AI_SERVICE_KEY`
- **规则兜底**：越界分数、编造 `articleId`、无证据的 `block`，全部由代码丢弃或降级
- **独立演进**：不共享代码、不共享数据库，唯一耦合面是 HTTP 契约

代价是 A 侧超时要放宽到 900s：出稿三站（`score` / `write` / `qa`）全开思考，单站就是分钟级。

## 2. 快速开始

环境要求：Python 3.11+。

```powershell
cd Teyvat-Guide-AISystem

python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"

Copy-Item .env.example .env
# 至少填两项：
#   AI_SERVICE_KEY                        .\.venv\Scripts\python.exe -c "import secrets;print(secrets.token_urlsafe(32))"
#   QIANWEN_API_KEY / QIANWEN_BASE_URL    （千问，主供应商）
#   DEEPSEEK_API_KEY / DEEPSEEK_BASE_URL  （DeepSeek，备用供应商）
#   两家可只配一家；都配则一家挂掉自动切另一家

.\.venv\Scripts\python.exe -m app.main    # 监听 127.0.0.1:8090（host/port 读 .env）
```

启动自检不通过会**直接失败**（缺密钥、缺上游 key、告警窗口配置矛盾等），不带病运行。

### 两种起法，端口都得对上 8090

| 起法 | 行为 |
| --- | --- |
| `python -m app.main` | 读 `.env` 的 host/port；开发热重载加 `$env:AI_RELOAD="1"` |
| `uvicorn app.main:app` | **不读**这两个值，默认跑 8000；用它就得显式 `--host 127.0.0.1 --port 8090` |

`teyvat-docs\daily-brief.ps1` 用的是后者，并额外监视 `prompts/`——提示词是最常改的东西，
只盯 `app/` 会出现「改了 `news.json` 但行为没变」。

> ⚠️ 本机 `--reload` 实测第一轮之后 WatchFiles 会静默，改 `.py` 不报错也不生效。
> 用 `.\daily-brief.ps1 doctor` 比对源码 mtime 与进程启动时间，不要靠猜。

### 冒烟与测试

```powershell
# 探活（免鉴权）
Invoke-RestMethod http://127.0.0.1:8090/health

# 上游连通性自检：换了 key / base_url / 上了新机器，先跑它
.\.venv\Scripts\python.exe scripts\smoke_llm.py

# 单测与格式
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m ruff check .
```

单测不访问网络：接口层测试把 LLM 工厂换成假实现，验证的是**规则与信封**，不是模型水平。
真实上游连通性只由 `scripts\smoke_llm.py` 覆盖。

## 3. 九个接口

`/v1/*` 与 `/metrics` 都要求 `X-AI-Key` 请求头；只有 `/health` 免鉴权（供业务服与探针使用）。

| 接口 | 用途 | 调模型次数 | 幂等 |
| --- | --- | --- | --- |
| `POST /v1/score` | 领域内打分排序，产出候选池 | 1 | 近似 |
| `POST /v1/compose` | 成稿：先定约束（PM），再按约束写（editor） | 2（+0~1 次重写） | 否 |
| `POST /v1/qa` | 质检：只报可定位的问题 | 1 | 近似 |
| `POST /v1/layout` | 排版：分组 + 标签 + 常量文案 | 0（纯模板） | 是 |
| `POST /v1/route` | 意图路由：10 个 intent + 槽位抽取 | 1 | 近似 |
| `POST /v1/route/stream` | 同上，SSE | 1 | 否 |
| `POST /v1/reply` | 措辞：把已执行的结果说成一句人话 | 1 | 否 |
| `POST /v1/reply/stream` | 同上，SSE | 1 | 否 |
| `POST /v1/search` | 联网检索：`answer` + 来源 URL + 上游实际检索词 | 1~N | 否 |

字段定义见 `app/schemas/`：`news`（score/compose/qa/layout）、`router`、`reply`、`search` 四份契约。

> `layout` 在本服务与 A 的 `ai_client` 里都已实现，但**流水线没有任何一处调用它**，
> 所以版式数据目前从未产出。
>
> `/v1/search` 用的是供应商的**服务端托管检索**（千问 `web_search` / DeepSeek
> `deepseek_web_search`），只拿回 URL，**不下载页面、不解析正文**；抓取与落库全在 A 侧。
>
> 检索轮次由模型自主决定，本服务控制不了；`SEARCH_BACKEND=auto` 一律走 Responses 通道，
> 只有它能拿到结构化来源 URL。

## 4. 模型不可信的部分，由代码兜底

这些规则**不依赖提示词自觉**，写在 chain 层：

| 站 | 规则 |
| --- | --- |
| `score` | 分数越界（<0 或 >100）丢弃；`articleId` 不在请求里丢弃；同 `keyFact` 归一化后重复只留高分者；超 `poolSize` 截断 |
| `compose` | `compose.pm` 产出显式 `{quota, style}`，`compose.editor` 按它写；超限只标 `violations[]`，**不截断、不改写**；只做一次自检重写，重写更差则保留原稿 |
| `qa` | `block` 必须带 `evidenceId` + 逐字出现在证据里的 `quote`；缺任一项或编造 `evidenceId` → 降级 `warn` 并记 `downgradedFrom`；文风问题只能 `info`；每条最多 3 个 issue |
| `layout` | 不调模型，分组/排序/footer 全是常量，结果可完全复现 |

被规则丢掉的部分会回显在 `droppedByRule` / `violations` 里——这是发现提示词退化的主要信号。

## 5. 档位与成本

六个档位定义在 `app/llm/profiles.py`。

| profile | thinking | effort | temperature | max_tokens | 用于 |
| --- | --- | --- | --- | --- | --- |
| `score` | 开 | high | `None` | 8192 | 打分排序 |
| `write` | 开 | high | `None` | 16384 | 成稿（PM 约束 + 落笔） |
| `qa` | 开 | high | `None` | 8192 | 质检 |
| `layout` | 关 | — | 0.0 | 1024 | 当前纯模板 |
| `route` | 关 | — | 0.1 | 800 | 意图路由 |
| `reply` | 关 | — | 0.5 | 400 | 对话措辞（温度太低会变电报体） |

出稿链三站全开思考：选稿、写稿、判事实都不能含糊，JSON 稳定性由 `generate_json` 的校验与
纠偏保证，不靠"关思考"。代价是单站耗时从秒级变成分钟级，超时因此放宽到 600s。

两个容易误解的点：

- **开思考时 `temperature` 无效**，`build_llm` / `ReasoningChat` 都会丢弃它，所以前三档统一置 `None`
- **推理内容也算进 completion**，`max_tokens` 才给到 8192 / 16384，太窄会把思考截断

单次请求可用 `with_thinking()` 覆盖开关，它返回新对象，不改共享的 `PROFILES` 表。

### 前缀缓存决定成本

上游缓存命中的输入单价约为未命中的 **1/50**。因此提示词严格「**稳定在前、动态在后**」：

```
score / compose.pm / compose.editor / qa / route / reply（稳定，来自 prompt store）
    → 请求级动态块（候选池、待检条目、约束、用户原话）   ← 每次变化
```

禁止在稳定段注入时间戳、随机数、每次变化的统计值——那会让整段前缀缓存失效。
动态块超预算时从后往前截断（`app/chains/assembly.py`），稳定段永远完整。

## 6. 配置

完整清单见 `.env.example`，密钥字段在那里始终为空。真正常改的：

| 变量 | 说明 |
| --- | --- |
| `AI_SERVICE_KEY` | 校验 `X-AI-Key`，**必须独立生成，禁止复用业务服密钥** |
| `ALLOW_INSECURE_DEV` | 仅本机调试；生产必须 `false` |
| `LLM_PRIMARY` / `LLM_FALLBACK` | 主备顺序（`qianwen` / `deepseek` / `off`） |
| `QIANWEN_*` / `DEEPSEEK_*` | 端点、密钥、两个模型名（LLM 与 search 各一） |
| `LLM_TIMEOUT_SECONDS` | 默认 600；出稿站开思考后单站即分钟级 |
| `SEARCH_BACKEND` / `SEARCH_STRATEGY` | 检索通道（`auto` / `responses` / `chat`）与策略（`turbo` / `max`） |
| `SYSTEM_BUDGET_TOKENS` | 动态块可用 token；稳定段永远优先 |
| `STRUCTURED_MAX_RETRIES` | 模型输出不合规时的纠偏重试次数（默认 1） |
| `COMPOSE_MAX_REWRITES` | 成稿站重写次数（0 或 1） |
| `PROMPT_STORE_MODE` | `file`（开发）/ `http`（生产，调业务服内部只读接口） |

两个容易配错的开关：

- `SEARCH_FORCED`（默认 `true`）**只对千问有效**。千问不强制就会凭记忆作答，`source` 为空；
  DeepSeek 指定 `tool_choice` 会直接 400。
- `LLM_PROVIDER_STYLE` 只在**单套部署**时需要（`auto` / `deepseek` / `qwen` / `none`）；
  双供应商下由各自的 provider 决定。

## 7. 错误码与重试

HTTP 状态码 == 响应体 `code`，取值见 `app/core/envelope.py`。

| code | 含义 | A 是否可重试 |
| --- | --- | --- |
| 400 | 入参不合法 / 超长 / 多传未知字段 | 否 |
| 401 | `X-AI-Key` 缺失或错误 | 否 |
| 404 | 路径不存在 | 否 |
| 429 | 上游限流 | 是（1 次） |
| 500 | 模型反复给出不可用结构（带 `data.raw`） | 是（1 次） |
| 502 / 503 / 504 | 上游错误 / 不可用 / 超时 | 是（1 次） |

统一信封 `{code, message, data}`，成功时 `code = 0`；**永不**透传上游原始错误与密钥。

> ⚠️ 本服务是三位码，业务服 A 是五位码（`40400` / `50000` 那套），**两边口径不一致**，
> A 侧必须自己映射。

## 8. Docker 部署（可选）

本地开发不需要 Docker，直接用 §2 的命令。

```powershell
cd Teyvat-Guide-AISystem
Copy-Item .env.example .env
docker compose up -d --build
docker compose ps      # 等状态变成 healthy
```

几个刻意的设计：

| 设计 | 原因 |
| --- | --- |
| compose 覆盖 `AI_SERVER_HOST=0.0.0.0` | `.env` 是 `127.0.0.1`，容器内监听回环会导致宿主访问不到 |
| 端口写成 `127.0.0.1:8090:8090` | 只绑宿主回环：A 能访问，公网访问不到 |
| 密钥走 `env_file` 而非 build args | `.dockerignore` 已排除 `.env`，密钥不进镜像层 |
| 非 root 用户（uid 10001） | 降低容器被攻破后的影响面 |
| 健康检查用 `urllib` | slim 镜像不带 curl |

> `Dockerfile` 尚未在装有 Docker 的环境实测构建（开发机未安装 Docker）。

## 9. 状态与边界

**当前不支持 / 已知限制**

- **不落库、不存会话**：需要历史回放请到 A 侧查 `run_artifact` / `run_log`
- **不产出 `traceId`**：全仓 `app/` 内零命中，跨服务日志只能靠 `requestId` + 时间戳人工对齐
- **不自己抓网页**：`/v1/search` 只回 URL，正文抽取与入库都在 A
- **`layout` 未接线**：接口可用但流水线没调用，版式数据从未产出
- **`scripts/gen_prompt_sql.py` 是上一代遗留**：硬读 `prompts/paimon.json`（仓库里只有
  `news.json`），实测直接 `FileNotFoundError`，不要拿它生成迁移

## 10. 目录

```text
app/
├── api/        路由：校验入参 → 调 chain → 套信封
├── chains/     业务规则：确定性逻辑写在这里，不写进提示词
├── llm/        模型调用：档位 / 供应商 / 主备切换 / 结构化校验
├── store/      提示词来源（file / http）+ TTL 缓存
├── schemas/    四份对外契约
└── core/       地基：settings / logger / envelope / metrics / alerting
prompts/news.json   开发默认提示词（score / compose / qa / route / reply）
```

依赖方向：`api → chains → llm/store`，`core` 被各层依赖但不反向依赖。

## 11. 文档

设计文档在兄弟仓 `teyvat-docs`：

| 想了解 | 看 |
| --- | --- |
| 服务定位与边界、超时预算 | `teyvat-docs/ai/01-AI服务定位与边界.md` |
| 四个站点的入参出参与失败降级 | `teyvat-docs/ai/02-新闻Agent设计.md` |
| 提示词分层与结构化输出 | `teyvat-docs/ai/03-Prompt工程.md` |
| 档位、重试、token 预算、降级阶梯 | `teyvat-docs/ai/05-LLM调用与成本治理.md` |
| 开发约定（改代码前先读） | 本仓 `AGENTS.md` |
