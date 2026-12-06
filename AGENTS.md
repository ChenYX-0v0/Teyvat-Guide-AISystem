# AGENTS.md · teyvat-ai 开发约定

给接手这个仓库的人（和 AI）看的操作手册。**先读这一页，再动代码。**

## 1. 这个服务是什么、不是什么

它是 `daily-brief`（业务服 A）的**独立生成端**：收结构化输入，出结构化 JSON。

**是**：
- 无状态：不落库、不存会话、不缓存用户数据
- 只做模型相关的事：打分、成稿、质检、排版，以及后加的意图路由、对话措辞、服务端托管检索
- 唯一对外耦合面是 HTTP 契约（`app/schemas/news.py`）

**不是**（做了就是越界，会返工）：
- ❌ **自己**抓网页 / 解析 RSS / 去重入库 —— 那是 A 的流水线
  > 📌 **`/v1/search` 不算越界，但要看清它做了什么**：它调用供应商的**服务端托管检索**
  > （千问 `web_search` / DeepSeek `deepseek_web_search`），拿回来的是**一串 URL**，
  > B **从不下载任何页面**、也不解析正文。下载 + 抽正文 + 落库全在 A 侧 `fetch.py`。
  > 边界没破，但别照着这一条否定 `/v1/search` 的合法性，也别把它做成"顺手抓正文"。
- ❌ 判内容合规的最终裁决 —— B 只给 `severity`，发不发由 A 决定
- ❌ 维护栏目词表 —— 中文名由 A 通过 `domainLabels` 传进来
- ❌ 接受前端直连 —— `CORS_ORIGINS` 默认留空，就是这个意思

> ⚠️ **2026-12-06 校正**：本节原写「唯一对外耦合面是 HTTP 契约（`app/schemas/news.py`）」。
> 实际契约已拆成 **`news` / `router` / `reply` / `search` 四个模块**，接口也从 4 个变成 9 个。

## 2. 目录与分层

```
api/      路由：只做「校验入参 → 调 chain → 套信封」
chains/   业务规则：确定性逻辑写在这里，不写在提示词里
llm/      模型调用：profiles（档位）/ providers（供应商）/ failover（主备切换）/
          deepseek（ChatOpenAI 工厂）/ invoke（消息适配）/ thinking（手写 payload 取
          reasoning_content）/ structured（JSON 校验重试）
schemas/  契约模型（news / router / reply / search）
store/    提示词来源（file / http）+ TTL 缓存
core/     地基：settings / logger / envelope / errors / security / tokens / metrics / alerting
```

依赖方向：`api → chains → llm/store`，`core` 被各层依赖但**不反向依赖**。

## 3. 三条硬规则

### 3.1 规则优先于提示词

凡是"能用代码判定的"，都不要指望模型自觉。现有例子：

| 场景 | 规则落点 |
| --- | --- |
| 分数越界 / 编造 articleId / 同事件重复 | `chains/score.py::_apply_rules` |
| 字数超限 | `chains/compose.py::_check_style`（只标 `violations`，不改写） |
| 无证据的 `block` | `chains/qa.py::_apply_rules`（降级 `warn` + `downgradedFrom`） |

新增模型调用时，**先想清楚"模型可能怎么坏"，把兜底写成代码**，再写提示词。

### 3.2 提示词稳定在前、动态在后

`chains/assembly.py` 负责组装。**禁止**在稳定段（`prompts/news.json` 里的场景内容）
注入日期、时间戳、随机值、每次变化的统计量——那会让上游前缀缓存整段失效，
命中差价约 50 倍。动态内容一律放进 `build_user_block(parts, budget_tokens=...)`。

### 3.3 契约字段用 camelCase

`app/schemas/news.py` 里的字段名直接写成 `finishReason` / `keyFact` / `droppedByRule` 这种
形态（不加 alias 生成器），与业务服 `daily-brief` 的契约逐字段对齐。
请求模型用 `extra="forbid"`（多传字段直接 400）；模型输出模型用 `extra="ignore"` +
全可选（先过规则再定生死，一条越界不该让整单失败）。

## 4. 新增一个任务站，按这个顺序改

1. `schemas/news.py`：加 `<Task>Request` / `<Task>Data`（响应）与 `<Task>ModelOutput`（模型输出，宽松）
2. `prompts/news.json`：加场景 key（如 `compose.pm`），`version` 递增
3. `chains/assembly.py`：加 `SCENE_<TASK>` 常量；`api/health.py` 的 `scenes` 列表同步
4. `llm/profiles.py`：决定用哪个档位。**注意出稿三站（score / write / qa）现为 `thinking=True, effort=high`**，
   此时 `temperature` 被丢弃、`max_tokens` 要留出推理空间；只有需要快速短输出的站才关思考
5. `chains/<task>.py`：`load_scene` → `build_user_block` → `generate_json` → **规则兜底**
6. `api/tasks.py`：加路由（`/v1/*` 必须挂 `require_ai_key`）
7. `tests/test_units.py` 补规则用例、`tests/test_api.py` 补接口用例（用 `FakeLLM`，不打真模型）

## 5. 改提示词

- 动 `prompts/news.json` 就把该场景的 `version` +1，并在改动说明里写清"为什么改"
- 提示词里**必须**保留输出结构说明（JSON 示例），否则 `structured.py` 的重试会频繁触发
- 改了之后跑一遍真机冒烟：`.\.venv\Scripts\python.exe scripts\smoke_llm.py`
- 观察 `structured.invalid_output` 日志频次：升高说明提示词或档位在退化

## 6. 本地开发

```powershell
.\.venv\Scripts\python.exe -m app.main                          # 启动
$env:AI_RELOAD="1"; .\.venv\Scripts\python.exe -m app.main      # 热重载
.\.venv\Scripts\python.exe -m pytest -q                         # 测试
.\.venv\Scripts\python.exe -m ruff check . --fix                # 格式
.\.venv\Scripts\python.exe scripts\smoke_llm.py                 # 上游连通性
```

提交前必须：`ruff check .` 全绿 + `pytest -q` 全绿。

## 7. 安全红线

- `AI_SERVICE_KEY` 与模型 key **只能**在 `.env`；`.env` 已在 `.gitignore`
- `.env.example` 里所有密钥字段必须永远为空
- 日志与响应**禁止**回显任何密钥；`/health` 只回显模型名、档位、场景名
- 8090 只绑回环；放公网必须加安全组 + 反向代理鉴权，且不属于本仓库职责
