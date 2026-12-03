# teyvat-ai · 每日新闻生成服务

基于 **LangChain + OpenAI 兼容端点**的独立 AI 服务，服务对象是 `daily-brief`（业务服 A）。
本服务只做一件事：**接收结构化输入，产出结构化 JSON**。

- 对外接口：`GET /health`、`GET /metrics`、`POST /v1/{score,compose,qa,layout}`
- **无状态**：不落业务库、不存会话、不抓取网页；重启即恢复，可水平复制
- 与业务服**完全独立**：不共享代码、不共享数据库，唯一耦合面是 HTTP 契约
- 模型密钥只在本服务；业务服只持有 `AI_SERVICE_KEY`

## 1. 快速开始

```powershell
cd Teyvat-Guide-AISystem

python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"

Copy-Item .env.example .env
# 至少填两项：
#   AI_SERVICE_KEY    .\.venv\Scripts\python.exe -c "import secrets;print(secrets.token_urlsafe(32))"
#   DEEPSEEK_API_KEY  上游模型密钥（Qwen / DeepSeek 均可，见 §5）

.\.venv\Scripts\python.exe -m app.main     # 监听 127.0.0.1:8090
```

> 启动入口只有 `python -m app.main`（会读 `.env` 的 host/port）。
> **不要**用裸 `uvicorn app.main:app`——它忽略 `.env` 端口，默认跑 8000。
> 开发热重载：`$env:AI_RELOAD="1"; .\.venv\Scripts\python.exe -m app.main`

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

## 2. 四个接口

| 接口 | 干什么 | 调几次模型 | 幂等 |
| --- | --- | --- | --- |
| `POST /v1/score` | 领域内打分排序，产出候选池 | 1 | 是（同输入同输出，温度 0.2） |
| `POST /v1/compose` | 成稿：先定约束，再按约束写 | 2（+0~1 次重写） | 否（有语言变化） |
| `POST /v1/qa` | 质检：只报可定位的问题 | 1 | 近乎幂等（温度 0.1） |
| `POST /v1/layout` | 排版：分组 + 标签 + 常量文案 | **0**（纯模板） | 是 |

字段定义见 `app/schemas/news.py`，与 `teyvat-docs/ai/02-新闻Agent设计.md` 逐字段对齐。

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

四站各一个档位（`app/llm/profiles.py`）。**全部关闭思考模式**：思考模式的输出更容易
夹带解释文字、破坏 JSON 可解析性；结构化输出的收益来自提示词与校验，不来自"想得更久"。

| profile | temperature | max_tokens | 用于 |
| --- | --- | --- | --- |
| `score` | 0.2 | 2048 | 打分排序 |
| `write` | 0.7 | 4096 | 成稿（要一点语言变化） |
| `qa` | 0.1 | 2048 | 质检（判事实，不做创作） |
| `layout` | — | — | 当前不调模型 |

### 前缀缓存（省钱关键）

上游缓存命中的输入单价约为未命中的 **1/50**。因此提示词严格「**稳定在前、动态在后**」：

```
score / compose.pm / compose.editor / qa（稳定，来自 prompt store）
    → 请求级动态块（候选池、待检条目、约束）   ← 每次变化
```

**不要**在稳定段注入时间戳、随机数、每次变化的统计值——那会让整段前缀缓存失效。
动态块超预算时**从后往前截断**（`app/chains/assembly.py`），稳定段永远完整。

## 4. 目录结构

```
app/
├── main.py                FastAPI 入口 / 异常处理 / lifespan
├── api/
│   ├── health.py           探活（免鉴权，回显模型与场景）
│   ├── tasks.py            四个任务接口
│   ├── metrics.py          指标 + 告警规则状态
│   └── deps.py             依赖注入
├── chains/
│   ├── assembly.py         提示词装配（稳定在前、动态在后）
│   ├── score.py            领域打分
│   ├── compose.py          成稿（PM + 编辑两步）
│   ├── qa.py               质检（含 block 降级）
│   └── layout.py           排版（纯模板）
├── core/                  settings / logger / envelope / errors / security / tokens / metrics / alerting
├── llm/
│   ├── deepseek.py         ChatOpenAI 工厂（供应商风格自适应）
│   ├── profiles.py         四站档位
│   ├── invoke.py           消息适配（文本 / token / finish_reason）
│   └── structured.py       JSON 提取 → 校验 → 纠偏重试 1 次
├── schemas/news.py        对外契约（请求严格、模型输出宽松）
└── store/                 提示词存储（file / http）+ TTL 缓存
prompts/news.json          开发默认提示词（score / compose.pm / compose.editor / qa）
```

分层纪律：`api → chains → llm/store`，`core` 被各层依赖但不反向依赖。

## 5. 配置

见 `.env.example`。关键项：

| 变量 | 说明 |
| --- | --- |
| `AI_SERVICE_KEY` | 校验 `X-AI-Key`，**必须独立生成，禁止复用业务服密钥** |
| `ALLOW_INSECURE_DEV` | 仅本机调试用；生产必须为 `false` |
| `DEEPSEEK_BASE_URL` / `LLM_MODEL` | OpenAI 兼容端点与模型 ID（变量名沿用 `DEEPSEEK_*` 以兼容旧部署） |
| `LLM_PROVIDER_STYLE` | `auto` / `deepseek` / `qwen` / `none`：思考参数形态 |
| `LLM_TIMEOUT_SECONDS` | 默认 55（业务服 60s，留 5s 余量） |
| `SYSTEM_BUDGET_TOKENS` | 动态块可用 token；稳定段永远优先 |
| `STRUCTURED_MAX_RETRIES` | 模型输出不合规时的纠偏重试次数（默认 1） |
| `COMPOSE_MAX_REWRITES` | 成稿站重写次数（0 或 1） |
| `PROMPT_STORE_MODE` | `file`（开发）/ `http`（生产，调业务服内部只读接口） |
| `LLM_MAX_CONCURRENCY` | 上游并发上限 |

## 6. 错误码

HTTP 状态码 == 响应体 `code`（业务服据此判断能否重试）：

| code | 含义 | 业务服是否可重试 |
| --- | --- | --- |
| 400 | 入参不合法 / 超长 / 多传未知字段 | ❌ |
| 401 | `X-AI-Key` 缺失或错误 | ❌ |
| 500 | 模型反复给出不可用结构（带 `data.raw`） | ✅（1 次） |
| 502 / 503 / 504 | 上游错误 / 限流 / 超时 | ✅（1 次） |

统一信封 `{code, message, data}`，**永不**透传上游原始错误与密钥。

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
