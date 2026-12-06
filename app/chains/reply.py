"""`/v1/reply`：把 A 已经执行完的事实，说成一句自然的中文。

为什么不做本地模板：模板只能覆盖「找到 N 份」这一种句式，用户一追问
「那篇讲什么的」「换个日期再找」就立刻露馅；而这里的输入是结构化的，
让模型组织措辞既不必编事实，也不必穷举句式。

确定性只留两处，其余交给模型：
1. **事实不进模型**：`facts` 原样序列化进去，模型只读；
2. **长度硬截断**：模型偶尔会写两句以上，超出 `maxChars` 就截，
   省得前端气泡被一段话撑开。

模型给空串不抛错，直接回空 —— 业务服据此退到自己的兜底句，别让一次
措辞失败把整轮对话变成 500。
"""

from __future__ import annotations

import json
import time
from collections.abc import AsyncIterator
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from app.chains.assembly import SCENE_REPLY, build_user_block, dynamic_budget, load_scene
from app.core.logger import get_logger
from app.core.settings import Settings
from app.llm.deepseek import build_llm
from app.llm.invoke import usage_from_raw
from app.llm.profiles import get_profile
from app.llm.structured import generate_json
from app.llm.thinking import ReasoningChat
from app.schemas.news import TokenUsage
from app.schemas.reply import ReplyData, ReplyModelOutput, ReplyRequest
from app.store.prompt_store import PromptStoreService

_log = get_logger()

# 历史只取最后几条：措辞需要的是「刚才说的是哪个东西」，不是完整对话记录
_HISTORY_TURNS = 6

# 流式版要纯文本：JSON 的 {"reply":" 会把气泡前两秒变成一串乱码。
# 不另开一个 scene，是因为措辞规则全在同一个提示词里，复制一份必然漂移。
_STREAM_SUFFIX = (
    "\n\n【本次为流式输出】直接输出这句话本身："
    "不要 JSON、不要引号、不要「回复：」这类前缀，也不要 Markdown。"
)


def _render(req: ReplyRequest) -> str:
    payload: dict[str, Any] = {
        "intent": req.intent,
        "maxChars": req.maxChars,
        # 放在 facts 前面：模型读上下文时先看见「用户在问什么」，
        # 再看见「手里有什么」，顺序反了容易写成事实播报
        "message": req.message,
        "facts": req.facts,
    }
    if req.history:
        payload["history"] = [
            {"role": turn.role, "content": turn.content.strip()[:200]}
            for turn in req.history[-_HISTORY_TURNS:]
        ]
    # 紧凑分隔符：这段是给模型读的，不是给人读的，别浪费 token 在缩进上
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def _clean(text: str | None, max_chars: int) -> str:
    """去掉模型常见的外壳：整段引号、前缀「回复：」、多余空行。"""
    raw = (text or "").strip()
    if not raw:
        return ""
    raw = raw.split("\n")[0].strip()
    if raw[:1] in {"「", "\"", "“", "'"} and raw[-1:] in {"」", "\"", "”", "'"}:
        raw = raw[1:-1].strip()
    for prefix in ("回复：", "回复:", "答：", "答:"):
        if raw.startswith(prefix):
            raw = raw[len(prefix) :].strip()
    return raw[:max_chars]


async def run_reply(
    settings: Settings, store: PromptStoreService, req: ReplyRequest
) -> ReplyData:
    system_text = await load_scene(store, SCENE_REPLY)
    user_text = build_user_block([_render(req)], budget_tokens=dynamic_budget(settings))

    profile = get_profile("reply")
    # req.model 是前端模型选择器选的那一项（`provider:model`）；空串用部署默认
    llm = build_llm(settings, profile, target=req.model)
    started = time.perf_counter()
    output, usage, _ = await generate_json(
        llm,
        [SystemMessage(content=system_text), HumanMessage(content=user_text)],
        ReplyModelOutput,
        scene=SCENE_REPLY,
        max_retries=settings.structured_max_retries,
    )
    elapsed_ms = int((time.perf_counter() - started) * 1000)
    reply = _clean(output.reply, req.maxChars)

    _log.info(
        "reply.completed",
        request_id=req.requestId,
        intent=req.intent,
        chars=len(reply),
        empty=not reply,
        elapsed_ms=elapsed_ms,
    )

    return ReplyData(
        reply=reply,
        tokens=usage,
        elapsedMs=elapsed_ms,
        model=llm.model_name,
    )


async def run_reply_stream(
    settings: Settings, store: PromptStoreService, req: ReplyRequest
) -> AsyncIterator[dict[str, Any]]:
    """`/v1/reply/stream`：把这句话一个字一个字吐出来。

    与 `/v1/reply` 的差别只有两点：提示词追加「直接输出文本」，以及边出边发。
    事实仍然只读不改——流式最容易出的 bug 就是模型顺手补一句 facts 里没有的话，
    所以 `_render(req)` 没有变化，约束还在原来那份提示词里。
    """
    system_text = f"{await load_scene(store, SCENE_REPLY)}{_STREAM_SUFFIX}"
    user_text = build_user_block([_render(req)], budget_tokens=dynamic_budget(settings))
    llm = ReasoningChat(settings, get_profile("reply"), target=req.model)

    started = time.perf_counter()
    parts: list[str] = []
    emitted = 0
    usage = TokenUsage()

    async for event in llm.astream(
        [SystemMessage(content=system_text), HumanMessage(content=user_text)]
    ):
        kind = event.get("type")
        if kind == "content":
            room = req.maxChars - emitted
            if room <= 0:
                continue
            # 硬截断在这里就做掉：先发出去再截，前端会看到文字倒退
            piece = str(event.get("text") or "")[:room]
            if not piece:
                continue
            emitted += len(piece)
            parts.append(piece)
            yield {"type": "delta", "text": piece}
        elif kind == "usage":
            usage = usage_from_raw(event.get("data"))
        # reasoning 忽略：措辞档位不开思考，正常也不会有

    text = _clean("".join(parts), req.maxChars)
    elapsed_ms = int((time.perf_counter() - started) * 1000)
    _log.info(
        "reply.stream_completed",
        request_id=req.requestId,
        intent=req.intent,
        chars=len(text),
        elapsed_ms=elapsed_ms,
    )

    yield {
        "type": "result",
        "data": ReplyData(
            reply=text,
            tokens=usage,
            elapsedMs=elapsed_ms,
            model=llm.model_name,
        ).model_dump(),
    }
