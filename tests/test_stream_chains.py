"""流式两站：`/v1/route/stream` 与 `/v1/reply/stream`。

不打网络：把 `ReasoningChat` 换成一个假的异步生成器，验证
1. 思考增量原样转发、路由的 JSON 正文不外泄；
2. 措辞流式输出是纯文本增量，末尾给权威全文；
3. 非思考模式的 route 直接复用普通链路（不起流）。
"""

import pytest

from app.chains import reply as reply_mod
from app.chains import router as router_mod
from app.core.settings import get_settings
from app.llm.structured import StructuredOutputError
from app.schemas.reply import ReplyRequest
from app.schemas.router import RouteData, RouteRequest


class FakeChat:
    """替身：`astream` 按脚本吐事件，`ainvoke` 不参与流式测试。"""

    model_name = "fake-model"

    def __init__(self, *args, **kwargs) -> None:
        pass

    async def astream(self, messages):  # noqa: ARG002 - 只关心脚本
        for event in self.script:
            yield event


def _install(monkeypatch, module, script: list[dict]) -> None:
    class Scripted(FakeChat):
        def __init__(self, *args, **kwargs) -> None:
            self.script = script

    monkeypatch.setattr(module, "ReasoningChat", Scripted)
    monkeypatch.setattr(module, "load_scene", _fake_load_scene)


async def _fake_load_scene(store, key):  # noqa: ARG001
    return "你是一个测试用的提示词"


async def _collect(gen):
    return [event async for event in gen]


def _route_request(thinking: bool = True) -> RouteRequest:
    return RouteRequest.model_validate(
        {"requestId": "t-1", "message": "今天的稿子呢", "thinking": thinking}
    )


# ---------------------------------------------------------------- route


@pytest.mark.asyncio
async def test_route_stream_forwards_reasoning_and_hides_json(monkeypatch):
    _install(
        monkeypatch,
        router_mod,
        [
            {"type": "reasoning", "text": "先判断是不是问今天"},
            {"type": "reasoning", "text": "的草稿"},
            # 正文是 JSON：必须被吞掉，不能出现在任何事件里
            {"type": "content", "text": '{"intent":"today","confidence":0.9,'},
            {"type": "content", "text": '"reply":"打开今天的草稿"}'},
            {"type": "usage", "data": {"prompt_tokens": 100, "completion_tokens": 20}},
        ],
    )

    events = await _collect(
        router_mod.run_route_stream(get_settings(), None, _route_request())
    )

    reasoning = "".join(e["text"] for e in events if e["type"] == "reasoning")
    assert reasoning == "先判断是不是问今天的草稿"
    assert all('"intent"' not in e.get("text", "") for e in events)

    result = events[-1]
    assert result["type"] == "result"
    assert result["data"]["intent"] == "today"
    assert result["data"]["reply"] == "打开今天的草稿"
    # 已经边出边发了，最终帧不重复带推理
    assert result["data"]["reasoning"] == ""


@pytest.mark.asyncio
async def test_route_stream_without_thinking_skips_the_stream(monkeypatch):
    """不开思考就没有可流的内容：直接跑普通链路，一次 result 收口。"""

    async def fake_run_route(settings, store, req):  # noqa: ARG001
        return RouteData(intent="help", reply="没听懂", slots={}, confidence=0.2)

    monkeypatch.setattr(router_mod, "run_route", fake_run_route)

    events = await _collect(
        router_mod.run_route_stream(get_settings(), None, _route_request(thinking=False))
    )

    help_data = RouteData(intent="help", reply="没听懂", slots={}, confidence=0.2).model_dump()
    assert events == [{"type": "result", "data": help_data}]


@pytest.mark.asyncio
async def test_route_stream_rejects_broken_json(monkeypatch):
    _install(monkeypatch, router_mod, [{"type": "content", "text": "这不是 JSON"}])

    with pytest.raises(StructuredOutputError):
        await _collect(
            router_mod.run_route_stream(get_settings(), None, _route_request())
        )


# ---------------------------------------------------------------- reply


def _reply_request(max_chars: int = 80) -> ReplyRequest:
    return ReplyRequest.model_validate(
        {
            "requestId": "t-2",
            "intent": "brief_lookup",
            "facts": {"found": 2},
            "maxChars": max_chars,
        }
    )


@pytest.mark.asyncio
async def test_reply_stream_emits_plain_text_deltas(monkeypatch):
    _install(
        monkeypatch,
        reply_mod,
        [
            {"type": "content", "text": "找到 2 份"},
            {"type": "content", "text": "，点开看。"},
            {"type": "usage", "data": {"prompt_tokens": 50, "completion_tokens": 8}},
        ],
    )

    events = await _collect(
        reply_mod.run_reply_stream(get_settings(), None, _reply_request())
    )

    deltas = "".join(e["text"] for e in events if e["type"] == "delta")
    assert deltas == "找到 2 份，点开看。"
    assert events[-1]["type"] == "result"
    assert events[-1]["data"]["reply"] == "找到 2 份，点开看。"
    # 流式不再吐 JSON 结构，前端拿到的就是人话
    assert "{" not in deltas


@pytest.mark.asyncio
async def test_reply_stream_cuts_at_max_chars(monkeypatch):
    """超长要在发之前截断：先发再截，用户会看到文字往回缩。"""
    _install(
        monkeypatch,
        reply_mod,
        [{"type": "content", "text": "好" * 200}],
    )

    events = await _collect(
        reply_mod.run_reply_stream(get_settings(), None, _reply_request(max_chars=40))
    )

    deltas = "".join(e["text"] for e in events if e["type"] == "delta")
    assert len(deltas) == 40
    assert len(events[-1]["data"]["reply"]) == 40
