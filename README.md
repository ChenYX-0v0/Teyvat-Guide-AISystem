# teyvat-ai · 每日新闻生成服务

基于 **LangChain + OpenAI 兼容端点**的独立 AI 服务，服务对象是 `daily-brief`（业务服 A）。
本服务只做一件事：**接收结构化输入，产出结构化 JSON**。

- 对外接口：`GET /health`、`GET /metrics`，以及 `POST /v1/` 下 **9 个**任务接口
  （`score` / `compose` / `qa` / `layout` / `route` / `route/stream` / `reply` / `reply/stream` / `search`）
- **无状态**：不落业务库、不存会话、不抓取网页；重启即恢复，可水平复制
- 与业务服**完全独立**：不共享代码、不共享数据库，唯一耦合面是 HTTP 契约
- 模型密钥只在本服务；业务服只持有 `AI_SERVICE_KEY`
- ⚠️ **不输出 `traceId`**（全仓 `app/` 内零命中）。跨服务日志串联目前只能靠 `requestId` + 时间戳人肉对齐。

## 1. 快速开始

```powershell
cd Teyvat-Guide-AISystem

python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"

Copy-Item .env.example .env
# 至少填两项：
#   AI_SERVICE_KEY    .\.venv\Scripts\python.exe -c "import secrets;print(secrets.token_urlsafe(32))"
#   QIANWEN_API_KEY + QIANWEN_BASE_URL   （千问，主供应商）
#   DEEPSEEK_API_KEY + DEEPSEEK_BASE_URL （DeepSeek，备用供应商）
#   两家可只配一家；都配则一家挂掉自动切另一家（见 §5）

.\.venv\Scripts\python.exe -m app.main     # 监听 127.0.0.1:8090（host/port 读 .env）
```

> 两种起法，端口都得对上 8090：
> `python -m app.main` 读 `.env` 的 host/port（开发热重载加 `$env:AI_RELOAD="1"`）；
> 裸 `uvicorn app.main:app` **不读**这两个值、会默认跑 8000，用它就得显式带上。
> `teyvat-docs\daily-brief.ps1` 起的是后者：
> `uvicorn app.main:app --host 127.0.0.1 --port 8090 --reload --reload-dir app --reload-dir prompts`
> （`prompts/` 必须一起监视：提示词是最常改的东西，只盯 `app/` 会出现「改了 news.json 但行为没变」。）
> ⚠️ 本机 `--reload` 实测**第一轮之后 WatchFiles 会静默**，改完 `.py` 不报错也不生效；
> 用 `.\daily-brief.ps1 doctor` 比源码 mtime 和进程启动时间，别靠猜。

启动自检不通过会**直接失败**（缺密钥、缺上游 key、告警窗口配置矛盾等），不带病运行。

### 冒烟验证

```powershell
# 1) 探活（免鉴权）
Invoke-RestMethod http://127.0.0.1:8090/health | ConvertTo-Json -Depth 5

# 2) 打分（推荐用 Python 客户端，绕开 PowerShell 的引号/编码坑）
.\.venv\Scripts\python.exe scripts\smoke_llm.py
```

`scripts/smoke_llm.py` 是上游连通性自检：换了 key / base_url / 上了新机器，先跑它。

### 测试

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m ruff check .
```

单测不访问网络；接口层测试把 LLM 工厂换成假实现，验证的是**规则与信封**，不是模型水平。

> 2026-12-06 实测：`pytest -q` **62 passed**（0.89s），`ruff check .` 全绿。
> 真实上游连通性另跑 `scripts\smoke_llm.py`，不在单测里。

## 2. 九个接口

| 接口 | 干什么 | 调几次模型 | 幂等 |
| --- | --- | --- | --- |
| `POST /v1/score` | 领域内打分排序，产出候选池 | 1 | 近似（同输入同档位，但开思考后不保证逐字一致） |
| `POST /v1/compose` | 成稿：先定约束（PM），再按约束写（editor） | 2（+0~1 次重写） | 否（有语言变化） |
| `POST /v1/qa` | 质检：只报可定位的问题 | 1 | 近似 |
| `POST /v1/layout` | 排版：分组 + 标签 + 常量文案 | **0**（纯模板） | 是 |
| `POST /v1/route` | 意图路由：10 个 intent + 槽位抽取 | 1 | 近似 |
| `POST /v1/route/stream` | 同上，SSE | 1 | 否 |
| `POST /v1/reply` | 措辞：把已执行的结果说成一句人话 | 1 | 否 |
| `POST /v1/reply/stream` | 同上，SSE | 1 | 否 |
| `POST /v1/search` | 联网检索：回 `answer` + 来源 URL + 上游实际检索词 | 1~N（模型自主多轮，**我们控制不了轮次**） | 否 |

**`layout` 的实际状态**：本服务侧已实现，业务服 `ai_client.layout()` 也已封装，
但**流水线里没有任何一处调用它**，所以版式数据目前从未产出。

字段定义见 `app/schemas/news.py`（`news` / `router` / `reply` / `search` 四个模块）。

### 服务端强制的确定性规则

模型不可信的部分，全部由代码兜底——这些规则**不依赖提示词自觉**：

**score**
- `score` 越界（<0 或 >100）→ 丢弃该条
- `articleId` 不在请求里 → 丢弃（模型编造的 id 不能进候选池）
- 同一条 `keyFact` 归一化后重复 → 只留高分者
- 超过 `poolSize` → 截断（不算失败）

**compose**
- 两步：`compose.pm` 产出显式 `{quota, style}`，`compose.editor` 按它写
- 超限只标 `violations[]`，**不截断、不改写**
- 只做**一次**自检重写；重写更差则保留原稿

**qa**
- `block` 必须带 `evidenceId` + `quote`，且 `quote` 需**逐字**出现在该证据里
- 缺任一项 / 编造 evidenceId → **降级 `warn`**，并记 `downgradedFrom`
- 文风类问题只能 `info`；每条最多 3 个 issue

**layout**
- 不调模型：分组、排序、footer 都是常量，结果可完全复现

被规则丢掉的部分会回显在 `droppedByRule` / `violations` 里，用于发现提示词退化。

## 3. 档位与提示词

六个档位（`app/llm/profiles.py`）。

**出稿链三站全开思考**（`score` / `write` / `qa` 均 `thinking=True, effort=high`），只有
`layout` / `route` / `reply` 关。理由写在 `profiles.py` 顶部：选稿、写稿、判事实都是不能含糊的
环节，多想一会儿换来的排序与措辞质量比那几十秒值钱；JSON 稳定性不靠"关思考"保证，而靠
`generate_json` 的校验与纠偏。**代价是单站耗时从秒级变成分分钟级**，超时因此放宽到 600s（见 §5）。

| profile | thinking | effort | temperature | max_tokens | 用于 |
| --- | --- | --- | --- | --- | --- |
| `score` | **开** | high | `None` | 8192 | 打分排序 |
| `write` | **开** | high | `None` | 16384 | 成稿（PM 约束 + 落笔，可能一次重写） |
| `qa` | **开** | high | `None` | 8192 | 质检（判事实，不改写） |
| `layout` | 关 | — | 0.0 | 1024 | 当前纯模板，不调模型 |
| `route` | 关 | — | 0.1 | 800 | 意图路由，输出短 JSON |
| `reply` | 关 | — | **0.5** | 400 | 对话措辞（温度太低会变成电报体） |

**开思考时 `temperature` 无效**——`build_llm` / `ReasoningChat` 都会丢弃它，所以前三档统一置
`None`，避免误以为生效。`max_tokens` 之所以给到 8192/16384，是因为**推理内容也算在
completion 里**，上限太窄会把思考截断。

单次请求可用 `with_thinking()` 覆盖开关；它返回新对象而不是改共享的 `PROFILES` 表。

### 前缀缓存（省钱关键）

上游缓存命中的输入单价约为未命中的 **1/50**。因此提示词严格「**稳定在前、动态在后**」：

```
score / compose.pm / compose.editor / qa / route / reply（稳定，来自 prompt store）
    → 请求级动态块（候选池、待检条目、约束、用户原话）   ← 每次变化
```

**不要**在稳定段注入时间戳、随机数、每次变化的统计值——那会让整段前缀缓存失效。
动态块超预算时**从后往前截断**（`app/chains/assembly.py`），稳定段永远完整。

## 4. 目录结构

```
app/
├── main.py                FastAPI 入口 / 异常处理 / lifespan
├── api/
│   ├── health.py           探活（免鉴权，回显供应商 / 模型 / 档位 / 场景）
│   ├── tasks.py            9 个任务接口（含 4 个 SSE 流式）
│   ├── metrics.py          指标 + 告警规则状态
│   └── deps.py             依赖注入
├── chains/
│   ├── assembly.py         提示词装配（稳定在前、动态在后）
│   ├── score.py            领域打分
│   ├── compose.py          成稿（PM + 编辑两步）
│   ├── qa.py               质检（含无证据 block 降级为 warn）
│   ├── layout.py           排版（纯模板）
│   ├── router.py           意图路由
│   ├── reply.py            对话措辞（含流式）
│   └── search.py           联网检索（responses / chat 双通道）
├── core/                  settings / logger / envelope / errors / security / tokens / metrics / alerting
├── llm/
│   ├── providers.py        供应商定义（千问主 / DeepSeek 备，含各自 search 工具名）
│   ├── failover.py         主备切换判定（`is_switchable`）；检索「没搜到」也算失败
│   ├── deepseek.py         ChatOpenAI 工厂（供应商风格自适应）
│   ├── thinking.py         手写 payload 取 `reasoning_content`（仅对话链需要）
│   ├── profiles.py         六档档位
│   ├── invoke.py           消息适配（文本 / token / finish_reason）
│   └── structured.py       JSON 提取 → 校验 → 纠偏重试 1 次
├── schemas/               news / router / reply / search 四份对外契约
└── store/                 提示词来源（base / file_store / http_store / prompt_store）+ TTL 缓存
prompts/news.json          开发默认提示词（score / compose.pm / compose.editor / qa / route / reply）
```

> ⚠️ `scripts/gen_prompt_sql.py` 是**上一代产品的遗留**：它硬读 `prompts/paimon.json`（仓库里只有 `news.json`），
> 场景名也还是 `paimon_base/rules/fewshot`，实测直接 `FileNotFoundError`。别拿它生成迁移。

分层纪律：`api → chains → llm/store`，`core` 被各层依赖但不反向依赖。

## 5. 配置

见 `.env.example`。关键项：

| 变量 | 说明 |
| --- | --- |
| `AI_SERVICE_KEY` | 校验 `X-AI-Key`，**必须独立生成，禁止复用业务服密钥** |
| `ALLOW_INSECURE_DEV` | 仅本机调试用；生产必须为 `false` |
| `LLM_PRIMARY` / `LLM_FALLBACK` | 主备顺序（`qianwen` / `deepseek` / `off`）；主不可用时自动切备用 |
| `QIANWEN_*` | 千问端点：`QIANWEN_API_KEY` / `QIANWEN_BASE_URL` / `QIANWEN_LLM_MODEL` / `QIANWEN_SEARCH_MODEL` |
| `DEEPSEEK_*` | DeepSeek 端点：`DEEPSEEK_API_KEY` / `DEEPSEEK_BASE_URL` / `DEEPSEEK_LLM_MODEL` / `DEEPSEEK_SEARCH_MODEL` |
| `DEEPSEEK_SUPPORTS_SEARCH` | 默认 `true`：DeepSeek 的服务端工具是 `deepseek_web_search`，声明对了就能检索 |
| `SEARCH_BACKEND` / `SEARCH_STRATEGY` | 检索通道（`auto` / `responses` / `chat`）与 strategy（`turbo` / `max`）。**`auto` 一律走 Responses**——只有它能拿到结构化来源 URL；chat 通道上游不回 `search_info`，来源只能从正文正则抽 |
| `SEARCH_FORCED` | 默认 `true`。**只对千问有效**：千问不强制就会凭记忆作答（`web_search_call` 一条没有 → `sources` 为空）；DeepSeek 指定 `tool_choice` 会直接 400 |
| `LLM_PROVIDER_STYLE` | 单套部署时才需要：`auto` / `deepseek` / `qwen` / `none`（双供应商下由各自的 provider 决定） |
| `LLM_TIMEOUT_SECONDS` | 默认 **600**（`settings.py:61`），`.env` 同为 600。出稿链开思考后单站就是分钟级，业务服总超时相应放到 **900s** |
| `SYSTEM_BUDGET_TOKENS` | 动态块可用 token；稳定段永远优先 |
| `STRUCTURED_MAX_RETRIES` | 模型输出不合规时的纠偏重试次数（默认 1） |
| `COMPOSE_MAX_REWRITES` | 成稿站重写次数（0 或 1） |
| `PROMPT_STORE_MODE` | `file`（开发）/ `http`（生产，调业务服内部只读接口） |
| `LLM_MAX_CONCURRENCY` | 上游并发上限 |

## 6. 错误码

HTTP 状态码 == 响应体 `code`（业务服据此判断能否重试）。取值见 `core/envelope.py:14-25`：

| code | 含义 | 业务服是否可重试 |
| --- | --- | --- |
| 400 | 入参不合法 / 超长 / 多传未知字段（请求模型 `extra="forbid"`） | ❌ |
| 401 | `X-AI-Key` 缺失或错误 | ❌ |
| 404 | 路径不存在 | ❌ |
| 429 | 上游限流 | ✅（1 次） |
| 500 | 模型反复给出不可用结构（带 `data.raw`） | ✅（1 次） |
| 502 / 503 / 504 | 上游错误 / 不可用 / 超时 | ✅（1 次） |

统一信封 `{code, message, data}`，**永不**透传上游原始错误与密钥。成功时 `code = 0`。

> ⚠️ **本服务是三位码，业务服 A 是五位码**（A 侧 `40400 / 50000` 这套）。
> 两边口径**不一致**，A 侧必须自己映射。

## 7. Docker 部署（可选）

本地开发不需要 Docker，直接用 §1 的命令。

```powershell
Copy-Item .env.example .env
docker compose up -d --build
docker compose ps      # 等状态变成 healthy
docker compose logs -f
```

几个刻意的设计：

| 设计 | 原因 |
| --- | --- |
| compose 覆盖 `AI_SERVER_HOST=0.0.0.0` | `.env` 是 `127.0.0.1`，容器内监听回环会导致宿主访问不到 |
| 端口写成 `127.0.0.1:8090:8090` | 只绑宿主回环：业务服能访问，公网访问不到（AI 服务不得暴露公网） |
| 密钥走 `env_file` 而非 build args | `.dockerignore` 已排除 `.env`，密钥不进镜像层 |
| 非 root 用户（uid 10001） | 降低容器被攻破后的影响面 |
| 健康检查用 `urllib` | slim 镜像不带 curl |
| 多阶段构建 | 运行镜像不含编译工具链 |

> `Dockerfile` 尚未在装有 Docker 的环境实测构建（开发机未安装 Docker）。
