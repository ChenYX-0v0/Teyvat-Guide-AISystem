"""纯函数单元测试：不启动服务、不访问网络。"""

import pytest
from langchain_core.messages import AIMessage

from app.chains.layout import FOOTER, FOOTER_SHORT, run_layout
from app.chains.qa import _apply_rules as qa_apply_rules
from app.chains.score import _apply_rules as score_apply_rules
from app.core.envelope import ErrorCode, fail, ok
from app.llm.invoke import extract_usage
from app.llm.profiles import PROFILES
from app.llm.structured import parse_json_object
from app.schemas.news import (
    LayoutInputItem,
    LayoutRequest,
    QaEvidence,
    QaItem,
    QaModelOutput,
    QaRequest,
    ScoreArticle,
    ScoreModelOutput,
    ScoreRequest,
    normalize_key,
)


def test_envelope_shape():
    assert ok({"a": 1}) == {"code": 0, "message": "ok", "data": {"a": 1}}
    assert fail(ErrorCode.UPSTREAM_UNAVAILABLE, "上游模型限流") == {
        "code": 503,
        "message": "上游模型限流",
        "data": None,
    }


def test_profiles_cover_every_task_stage():
    # 每加一个任务站就补一个档位：route 判意图、reply 只做措辞
    assert set(PROFILES) == {"score", "write", "qa", "layout", "route", "reply"}
    # 出稿三站（选稿 / 写稿 / 质检）全开思考：这三个环节的推理原文要能回放
    for name in ("score", "write", "qa"):
        profile = PROFILES[name]
        assert profile.thinking is True
        assert profile.thinking_param["type"] == "enabled"
        # 思考模式下温度无效，配了只会误导
        assert profile.temperature is None
        # 推理也占 completion 额度，上限必须比「只出 JSON」宽
        assert profile.max_tokens >= 8192
    # 对话两站仍是关思考：聊天要快，且不需要把推理给用户
    for name in ("route", "reply", "layout"):
        profile = PROFILES[name]
        assert profile.thinking is False
        assert profile.thinking_param == {"type": "disabled"}


def test_usage_extraction_from_raw_metadata():
    message = AIMessage(
        content="hi",
        response_metadata={
            "token_usage": {
                "prompt_tokens": 812,
                "completion_tokens": 233,
                "total_tokens": 1045,
                "prompt_cache_hit_tokens": 700,
                "completion_tokens_details": {"reasoning_tokens": 120},
            }
        },
    )
    usage = extract_usage(message)
    assert (usage.input, usage.output, usage.total) == (812, 233, 1045)
    assert usage.cached == 700
    assert usage.reasoning == 120


def test_usage_extraction_from_usage_metadata():
    message = AIMessage(
        content="hi",
        usage_metadata={
            "input_tokens": 10,
            "output_tokens": 5,
            "total_tokens": 15,
            "input_token_details": {"cache_read": 8},
        },
    )
    usage = extract_usage(message)
    assert (usage.input, usage.output, usage.total, usage.cached) == (10, 5, 15, 8)


def test_parse_json_object_tolerates_fence_and_prose():
    assert parse_json_object('```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json_object('好的，结果如下：{"a": 2} 以上。') == {"a": 2}


def test_parse_json_object_rejects_non_object():
    with pytest.raises(ValueError):
        parse_json_object("[1, 2, 3]")
    with pytest.raises(ValueError):
        parse_json_object("完全不是 JSON")


def test_normalize_key_ignores_punctuation_and_case():
    assert normalize_key("OpenAI 发布 GPT-5！") == normalize_key("openai发布gpt5")


# ---------------------------------------------------------------- score 规则


def _score_request() -> ScoreRequest:
    return ScoreRequest(
        requestId="t-1",
        domain="ai-infra",
        date="2026-12-01",
        poolSize=2,
        articles=[
            ScoreArticle(articleId=1001, title="A"),
            ScoreArticle(articleId=1002, title="B"),
            ScoreArticle(articleId=1003, title="C"),
        ],
    )


def test_score_rules_drop_bogus_id_and_out_of_range_score():
    output = ScoreModelOutput.model_validate(
        {
            "candidates": [
                {"articleId": 1001, "score": 80, "keyFact": "上下文 1M"},
                {"articleId": 9999, "score": 70, "keyFact": "编造的 id"},
                {"articleId": 1002, "score": 150, "keyFact": "分数越界"},
                {"articleId": 1003, "score": 60},
            ],
            "dropped": [],
        }
    )
    candidates, dropped = score_apply_rules(_score_request(), output)

    assert [item.articleId for item in candidates] == [1001]
    reasons = {item.articleId: item.reason for item in dropped}
    assert "不在请求内" in reasons[9999]
    assert "score 越界" in reasons[1002]
    assert "keyFact 为空" in reasons[1003]


def test_score_rules_dedupe_same_event_and_truncate_to_pool():
    output = ScoreModelOutput.model_validate(
        {
            "candidates": [
                {"articleId": 1001, "score": 70, "keyFact": "GPT-5 发布，定价下调"},
                {"articleId": 1002, "score": 88, "keyFact": "GPT5 发布 定价下调！"},
                {"articleId": 1003, "score": 50, "keyFact": "另一件事"},
            ]
        }
    )
    candidates, dropped = score_apply_rules(_score_request(), output)

    # 同事件只留高分者，且总数不超过 poolSize
    assert [item.articleId for item in candidates] == [1002, 1003]
    assert all(item.articleId != 1001 for item in candidates)
    assert any(item.articleId == 1001 for item in dropped)


# ---------------------------------------------------------------- qa 规则


def _qa_request() -> QaRequest:
    return QaRequest(
        requestId="t-2",
        items=[
            QaItem(
                itemRank=1,
                headline="增长 40%",
                fact="本季增长 40%",
                evidenceCandidates=[
                    QaEvidence(evidenceId="e-1", text="财报显示，本季度同比增长 30%。")
                ],
            )
        ],
    )


def test_qa_downgrades_block_without_verbatim_quote():
    output = QaModelOutput.model_validate(
        {
            "issues": [
                {
                    "itemRank": 1,
                    "severity": "block",
                    "kind": "fact",
                    "message": "数字对不上",
                    "evidenceId": "e-1",
                    "quote": "同比增长 40%",  # 证据里没有这句
                }
            ]
        }
    )
    issues = qa_apply_rules(_qa_request(), output)

    assert len(issues) == 1
    assert issues[0].severity == "warn"
    assert issues[0].downgradedFrom == "block"


def test_qa_keeps_block_with_verbatim_quote():
    output = QaModelOutput.model_validate(
        {
            "issues": [
                {
                    "itemRank": 1,
                    "severity": "block",
                    "kind": "fact",
                    "message": "原文为 30%",
                    "evidenceId": "e-1",
                    "quote": "同比增长 30%",
                }
            ]
        }
    )
    issues = qa_apply_rules(_qa_request(), output)

    assert issues[0].severity == "block"
    assert issues[0].downgradedFrom is None


def test_qa_forces_style_issues_to_info_and_caps_three_per_item():
    many = [
        {"itemRank": 1, "severity": "block", "kind": "style", "message": f"文风问题{i}"}
        for i in range(5)
    ]
    issues = qa_apply_rules(_qa_request(), QaModelOutput.model_validate({"issues": many}))

    assert len(issues) == 3  # 一条最多 3 个
    assert all(issue.severity == "info" for issue in issues)  # 文风只能是 info


def test_qa_drops_issues_with_unknown_item_rank():
    output = QaModelOutput.model_validate(
        {"issues": [{"itemRank": 99, "severity": "warn", "message": "定位不到"}]}
    )
    assert qa_apply_rules(_qa_request(), output) == []


# ---------------------------------------------------------------- layout


def test_layout_groups_by_domain_and_orders_by_rank():
    req = LayoutRequest(
        requestId="t-3",
        date="2026-12-01",
        title="12月1日 每日新闻",
        quote="把注意力放在能改变结果的事上",
        items=[
            LayoutInputItem(rank=2, domain="hardware", headline="H2", fact="2 纳秒"),
            LayoutInputItem(rank=1, domain="ai-infra", headline="H1", fact="1 万卡"),
            LayoutInputItem(rank=3, domain="ai-infra", headline="H3", fact="30%"),
        ],
        domainLabels={"ai-infra": "AI 基建"},
    )
    data = run_layout(req)

    assert [section.domain for section in data.sections] == ["ai-infra", "hardware"]
    assert data.sections[0].label == "AI 基建"
    assert data.sections[0].items[0].rank == 1
    assert data.sections[0].items[1].rank == 3
    assert data.sections[1].label == "hardware"  # 没给中文名就回落到 key
    assert data.footer == FOOTER


def test_layout_marks_short_version():
    req = LayoutRequest(
        requestId="t-4",
        date="2026-12-01",
        title="短版",
        items=[LayoutInputItem(rank=1, domain="ai-infra", headline="H", fact="1%")],
        shortVersion=True,
    )
    data = run_layout(req)
    assert data.shortVersion is True
    assert data.footer == FOOTER_SHORT


# ---------------------------------------------------------------- compose 规则


def test_compose_marks_violations_without_rewriting():
    """超限只标 violations，不截断、不改写；编造的 articleId 直接丢。"""
    from app.chains.compose import _to_items
    from app.schemas.news import ComposeCandidate, ComposeEditorOutput, ComposeRequest, ComposeStyle

    req = ComposeRequest(
        requestId="t-5",
        date="2026-12-01",
        profile={
            "domains": {"ai-infra": 2},
            "density": "standard",
            "tone": "neutral",
            "wantWhy": True,
        },
        candidates=[
            ComposeCandidate(
                articleId=1001, domain="ai-infra", score=86, keyFact="上下文 1M", title="A"
            ),
            ComposeCandidate(articleId=1002, domain="ai-infra", score=70, keyFact="B", title="B"),
        ],
    )
    output = ComposeEditorOutput.model_validate(
        {
            "items": [
                {
                    "articleId": 1001,
                    "headline": "这是一个故意写得非常长的标题用来触发字数上限规则",
                    "fact": "没有数字",
                },
                {"articleId": 9999, "headline": "编造", "fact": "10%"},
                {"articleId": 1002, "headline": "合规标题", "fact": "增长 30%"},
            ]
        }
    )
    items, violations = _to_items(req, output, ComposeStyle(maxHeadlineChars=10, maxFactChars=20))

    assert [item.articleId for item in items] == [1001, 1002]  # 9999 被丢
    assert [item.rank for item in items] == [1, 2]
    assert len(violations) == 1
    assert any("headline" in problem for problem in items[0].violations)
    assert any("数字" in problem for problem in items[0].violations)
