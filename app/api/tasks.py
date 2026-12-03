"""任务型接口：`/v1/score`、`/v1/compose`、`/v1/qa`、`/v1/layout`、`/v1/route`。

全部挂 `X-AI-Key`（无鉴权不得暴露 `/v1/*`）。本层只做三件事：
校验入参（pydantic）→ 调对应 chain → 套统一信封。业务规则都在 chain 里。
"""

from typing import Annotated, Any

from fastapi import APIRouter, Depends

from app.api.deps import get_app_settings, get_prompt_store
from app.chains.compose import run_compose
from app.chains.layout import run_layout
from app.chains.qa import run_qa
from app.chains.router import run_route
from app.chains.score import run_score
from app.chains.search import run_search
from app.core.envelope import ok
from app.core.security import require_ai_key
from app.core.settings import Settings
from app.schemas.news import (
    ComposeRequest,
    LayoutRequest,
    QaRequest,
    ScoreRequest,
)
from app.schemas.router import RouteRequest
from app.schemas.search import SearchRequest
from app.store.prompt_store import PromptStoreService

router = APIRouter(prefix="/v1", tags=["tasks"], dependencies=[Depends(require_ai_key)])

SettingsDep = Annotated[Settings, Depends(get_app_settings)]
StoreDep = Annotated[PromptStoreService, Depends(get_prompt_store)]


@router.post("/score")
async def score(payload: ScoreRequest, settings: SettingsDep, store: StoreDep) -> dict[str, Any]:
    """领域打分：排序 + 一条关键事实，产出候选池。"""
    data = await run_score(settings, store, payload)
    return ok(data.model_dump())


@router.post("/compose")
async def compose(
    payload: ComposeRequest, settings: SettingsDep, store: StoreDep
) -> dict[str, Any]:
    """成稿：内部两次调用（定约束 → 按约束写），对调用方只算一次请求。"""
    data = await run_compose(settings, store, payload)
    return ok(data.model_dump())


@router.post("/qa")
async def qa(payload: QaRequest, settings: SettingsDep, store: StoreDep) -> dict[str, Any]:
    """质检：只报可定位的问题；无证据的 block 会被降级为 warn。"""
    data = await run_qa(settings, store, payload)
    return ok(data.model_dump())


@router.post("/layout")
async def layout(payload: LayoutRequest) -> dict[str, Any]:
    """排版：纯模板，不调模型、不花 token。"""
    return ok(run_layout(payload).model_dump())


@router.post("/route")
async def route(
    payload: RouteRequest, settings: SettingsDep, store: StoreDep
) -> dict[str, Any]:
    """意图路由：一句话 → `{intent, slots, reply}`，执行仍归业务服。"""
    data = await run_route(settings, store, payload)
    return ok(data.model_dump())


@router.post("/search")
async def search(payload: SearchRequest, settings: SettingsDep) -> dict[str, Any]:
    """联网检索：Responses API + `web_search`，返回答案与来源链接。

    与其余四个任务站不同，这里**不做结构化校验**：模型自主多轮检索后给的是一段
    自然语言回答，强套 schema 只会逼它编一个。来源只有 URL（协议如此）。
    """
    data = await run_search(settings, payload)
    return ok(data.model_dump())
