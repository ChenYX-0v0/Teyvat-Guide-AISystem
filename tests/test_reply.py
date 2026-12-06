"""措辞与路由的新口径：只吃事实、不补固定话术、源可以只给名字。"""

from app.chains.reply import _clean, _render
from app.chains.router import _apply_rules, _render_context
from app.schemas.reply import ReplyRequest
from app.schemas.router import RouteModelOutput, RouteRequest


def _request(message: str = "加个量子位", **context):
    return RouteRequest.model_validate(
        {
            "requestId": "t-1",
            "message": message,
            "context": context or None,
        }
    )


def _out(**kwargs):
    return RouteModelOutput.model_validate(kwargs)


# ---------------------------------------------------------------- route 规则


def test_source_can_be_created_from_name_only():
    """只说了源名：放行并标 needsUrl，由 A 联网找地址，不要先追问。"""
    intent, slots, reply = _apply_rules(
        _request(), _out(intent="source_create", sourceName="量子位")
    )

    assert intent == "source_create"
    assert slots == {"name": "量子位", "needsUrl": True}
    assert reply == ""


def test_source_without_name_or_url_still_asks():
    intent, slots, reply = _apply_rules(_request(), _out(intent="source_create"))

    assert intent == "help"
    assert slots == {}
    assert "源" in reply


def test_invalid_intent_does_not_append_a_canned_line():
    """意图越界只降级，不补「我只会做简报相关的活」这种固定话术。"""
    intent, slots, reply = _apply_rules(_request(), _out(intent="fly_to_moon"))

    assert intent == "help"
    assert slots == {}
    assert reply == ""


def test_history_is_rendered_into_the_route_prompt():
    req = _request(
        "就那个",
        history=[
            {"role": "user", "content": "核实 OpenAI 上周发布新模型"},
            {"role": "assistant", "content": "库里没有，联网查到 12 个来源。"},
        ],
    )

    text = _render_context(req)

    assert "就那个" in text
    assert "用户：核实 OpenAI 上周发布新模型" in text
    assert "助手：库里没有" in text


def test_web_switch_is_visible_to_the_model():
    """关掉联网时要写进上下文，否则模型照旧说「我去联网核实」。"""
    off = _request("核实一下", webEnabled=False, today="2026-12-04")
    assert "联网检索：用户已关闭" in _render_context(off)

    # 默认是开的：这一行不该出现，白占 token 还会让前缀缓存每次都不一样
    on = _request("核实一下", today="2026-12-04")
    assert "联网检索" not in _render_context(on)


# ---------------------------------------------------------------- reply


def _reply_request(**kwargs):
    payload = {
        "requestId": "t-2",
        "intent": "brief_lookup",
        "facts": {"found": 3, "items": [{"title": "12月3日 每日新闻"}]},
        "maxChars": 80,
    }
    payload.update(kwargs)
    return ReplyRequest.model_validate(payload)


def test_render_keeps_facts_verbatim():
    text = _render(_reply_request(history=[{"role": "user", "content": "查昨天的"}]))

    assert '"found":3' in text
    assert "12月3日 每日新闻" in text
    assert "查昨天的" in text
    # 事实是给模型读的，别把中文转成 \uXXXX
    assert "\\u" not in text


def test_message_is_rendered_before_facts():
    """本轮原句要进 prompt，而且要排在 facts 前面。

    排在后面时模型习惯先看到「有哪些数据」再顺手播报，问法就被淹没了。
    """
    text = _render(_reply_request(message="上次讲芯片的那份稿子呢"))

    assert '"message":"上次讲芯片的那份稿子呢"' in text
    assert text.index('"message"') < text.index('"facts"')


def test_message_defaults_to_empty_for_old_callers():
    """老调用方不带 message 也要能过校验，否则上线即 400。"""
    assert _reply_request().message == ""


def test_clean_strips_model_wrapping():
    assert _clean("「库里没有，联网查到 12 个来源。」", 80) == "库里没有，联网查到 12 个来源。"
    assert _clean("回复：找到 3 份。", 80) == "找到 3 份。"
    # 多段就取第一段，别让气泡被一整段撑开
    assert _clean("找到 3 份。\n另外还有 2 份更早的。", 80) == "找到 3 份。"


def test_clean_truncates_to_max_chars():
    assert len(_clean("好" * 200, 40)) == 40
    assert _clean(None, 40) == ""


def test_reply_request_accepts_empty_facts():
    """help 也可能来问措辞：没有事实也要能过校验，不能 400。"""
    req = _reply_request(intent="help", facts={})
    assert req.facts == {}
