"""任务型接口：`/v1/score`、`/v1/compose`、`/v1/qa`、`/v1/layout`、`/v1/route`、`/v1/reply`
（后两者另有 `/stream` 流式版）。

全部挂 `X-AI-Key`（无鉴权不得暴露 `/v1/*`）。本层只做三件事：
校验入参（pydantic）→ 调对应 chain → 套统一信封。业务规则都在 chain 里。

流式接口不套信封：`data: {…}` 一行一个事件，末尾用 `{"type":"result"}` 收口，
出错则发 `{"type":"error"}`——响应头早就发出去了，改不了状态码。
"""

import json
from collections.abc import AsyncIterator
from typing import Annotated, Any

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse

from app.api.deps import get_app_settings, get_prompt_store
from app.chains.compose import run_compose
from app.chains.layout import run_layout
from app.chains.qa import run_qa
from app.chains.reply import run_reply, run_reply_stream
from app.chains.router import run_route, run_route_stream
from app.chains.score import run_score
from app.chains.search import run_search
from app.core.envelope import ErrorCode, ok
from app.core.errors import AIServiceError
from app.core.logger import get_logger
from app.core.security import require_ai_key
from app.core.settings import Settings
from app.schemas.news import (
    ComposeRequest,
    LayoutRequest,
    QaRequest,
    ScoreRequest,
)
from app.schemas.reply import ReplyRequest
from app.schemas.router import RouteRequest
from app.schemas.search import SearchRequest
from app.store.prompt_store import PromptStoreService

_log = get_logger()

router = APIRouter(prefix="/v1", tags=["tasks"], dependencies=[Depends(require_ai_key)])

_SSE_HEADERS = {
    "Cache-Control": "no-cache",
    "Connection": "keep-alive",
    # 反代不关缓冲的话，事件会被攒到连接结束才一起吐出来
    "X-Accel-Buffering": "no",
}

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


def _sse(event: dict[str, Any]) -> str:
    return f"data: {json.dumps(event, ensure_ascii=False)}\n\n"


async def _sse_guard(
    events: AsyncIterator[dict[str, Any]], scene: str
) -> AsyncIterator[str]:
    """把链路异常翻成 error 帧。

    流式响应一旦开始，HTTP 状态码就改不了了；直接把异常抛出去，
    调用方只会看到连接被掐断，拿不到任何原因。
    """
    try:
        async for event in events:
            yield _sse(event)
    except AIServiceError as exc:
        _log.warning("stream.failed", scene=scene, code=exc.code, message=exc.message)
        yield _sse({"type": "error", "code": exc.code, "message": exc.message})
    except Exception as exc:  # pragma: no cover - 兜底，正常路径不该走到
        _log.errorw("stream.unhandled", scene=scene, error=str(exc)[:200])
        yield _sse(
            {"type": "error", "code": ErrorCode.INTERNAL, "message": "AI 服务内部错误"}
        )


def _streaming(events: AsyncIterator[dict[str, Any]], scene: str) -> StreamingResponse:
    return StreamingResponse(
        _sse_guard(events, scene), media_type="text/event-stream", headers=_SSE_HEADERS
    )


@router.post("/reply")
async def reply(
    payload: ReplyRequest, settings: SettingsDep, store: StoreDep
) -> dict[str, Any]:
    """措辞：业务服查完库，把事实交过来，换一句可以直接进气泡的人话。

    与 route 的分工：route 决定「干什么」，这里只决定「怎么说」。
    输入全是 A 整理好的事实，模型不查库、不判意图。
    """
    data = await run_reply(settings, store, payload)
    return ok(data.model_dump())


@router.post("/reply/stream")
def reply_stream(
    payload: ReplyRequest, settings: SettingsDep, store: StoreDep
) -> StreamingResponse:
    """流式措辞：`delta` 逐块给文本，末尾 `result` 给最终全文与用量。

    最终全文才权威：`_clean` 会去掉模型自带的外壳（引号、「回复：」），
    调用方收到 `result` 后应当用它覆盖前面流式拼出来的内容。
    """
    return _streaming(run_reply_stream(settings, store, payload), "reply")


@router.post("/route/stream")
def route_stream(
    payload: RouteRequest, settings: SettingsDep, store: StoreDep
) -> StreamingResponse:
    """流式路由：`reasoning` 增量边生成边下发，末尾 `result` 给最终判定。

    正文（那段 JSON）**不转发**：把半截 JSON 显示给用户没有任何价值，
    而且会让「思考内容」和「答案」在视觉上混在一起。
    """
    return _streaming(run_route_stream(settings, store, payload), "route")


@router.post("/search")
async def search(payload: SearchRequest, settings: SettingsDep) -> dict[str, Any]:
    """联网检索：Responses API + `web_search`，返回答案与来源链接。

    与其余四个任务站不同，这里**不做结构化校验**：模型自主多轮检索后给的是一段
    自然语言回答，强套 schema 只会逼它编一个。来源只有 URL（协议如此）。
    """
    data = await run_search(settings, payload)
    return ok(data.model_dump())
