"""接口层测试：鉴权、信封、契约收紧、四站链路（LLM 被 mock，不花上游额度）。"""

import json
from typing import Any

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from app.main import app

HEADERS = {"X-AI-Key": "test-key"}


class FakeLLM:
    """按预设序列吐 JSON；用完继续返回 `{}`（用于验证"结构不对就报错"）。"""

    model_name = "fake-model"

    def __init__(self, payloads: list[str]) -> None:
        self._payloads = list(payloads)
        self.calls = 0

    async def ainvoke(self, messages: Any) -> AIMessage:
        self.calls += 1
        text = self._payloads.pop(0) if self._payloads else "{}"
        return AIMessage(
            content=text,
            response_metadata={
                "token_usage": {
                    "prompt_tokens": 100,
                    "completion_tokens": 20,
                    "total_tokens": 120,
                    "prompt_cache_hit_tokens": 80,
                }
            },
        )


@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


def _patch(monkeypatch, module: str, payloads: list[Any]) -> None:
    """dict 会被序列化成 JSON；str 原样吐出（用来构造"非 JSON"的坏响应）。

    出稿三站现在走 `build_reasoning_llm`（要思考原文），所以打桩点跟着换。
    """
    texts = [
        item if isinstance(item, str) else json.dumps(item, ensure_ascii=False)
        for item in payloads
    ]
    monkeypatch.setattr(
        f"{module}.build_reasoning_llm", lambda settings, profile, **kwargs: FakeLLM(texts)
    )


# ---------------------------------------------------------------- 基础


def test_health_is_public_and_hides_keys(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["code"] == 0
    assert body["data"]["status"] == "up"
    assert "test-key" not in json.dumps(body)  # 不泄漏任何密钥
    assert "score" in body["data"]["extras"]["profiles"]


def test_missing_key_rejected(client):
    resp = client.post("/v1/score", json={})
    assert resp.status_code == 401
    assert resp.json() == {"code": 401, "message": "缺少 X-AI-Key", "data": None}


def test_wrong_key_rejected(client):
    resp = client.post("/v1/score", json={}, headers={"X-AI-Key": "bad"})
    assert resp.status_code == 401


def test_missing_body_returns_400_envelope(client):
    resp = client.post("/v1/score", json={}, headers=HEADERS)
    assert resp.status_code == 400
    assert resp.json()["code"] == 400


def test_extra_field_is_rejected(client):
    """契约收紧：多传字段直接 400（`ai/01` §4.3）。"""
    resp = client.post(
        "/v1/layout",
        json={
            "requestId": "t",
            "date": "2026-12-01",
            "title": "x",
            "items": [{"rank": 1, "domain": "d", "headline": "h", "fact": "1%"}],
            "unexpected": "多传的字段",
        },
        headers=HEADERS,
    )
    assert resp.status_code == 400


# ---------------------------------------------------------------- score


def _score_body() -> dict:
    return {
        "requestId": "r-1",
        "domain": "ai-infra",
        "date": "2026-12-01",
        "poolSize": 2,
        "articles": [
            {"articleId": 1001, "title": "上下文涨到 1M", "excerpt": "官方博客"},
            {"articleId": 1002, "title": "另一条"},
        ],
    }


def test_score_success_envelope(client, monkeypatch):
    _patch(
        monkeypatch,
        "app.chains.score",
        [
            {
                "candidates": [
                    {"articleId": 1001, "score": 86, "keyFact": "上下文 1M", "reason": "官方一手"},
                    {"articleId": 7777, "score": 90, "keyFact": "编造的 id"},
                ],
                "dropped": [{"articleId": 1002, "reason": "与 1001 同一事件"}],
            }
        ],
    )
    resp = client.post("/v1/score", json=_score_body(), headers=HEADERS)
    assert resp.status_code == 200

    body = resp.json()
    assert body["code"] == 0
    data = body["data"]
    assert data["model"] == "fake-model"
    assert [item["articleId"] for item in data["candidates"]] == [1001]
    assert data["dropped"] == [{"articleId": 1002, "reason": "与 1001 同一事件"}]
    assert data["droppedByRule"][0]["articleId"] == 7777
    assert data["tokens"]["cached"] == 80


def test_score_reports_raw_when_model_output_is_not_json(client, monkeypatch):
    # 两次都给出非 JSON：重试 1 次后仍失败 → 50000 + data.raw（`ai/02` §6）
    _patch(monkeypatch, "app.chains.score", ["这不是 JSON", "还不是 JSON"])
    resp = client.post("/v1/score", json=_score_body(), headers=HEADERS)

    assert resp.status_code == 500
    body = resp.json()
    assert body["code"] == 500
    assert body["data"]["raw"] == "还不是 JSON"


# ---------------------------------------------------------------- compose


def _compose_body() -> dict:
    return {
        "requestId": "r-2",
        "date": "2026-12-01",
        "profile": {
            "domains": {"ai-infra": 1},
            "density": "standard",
            "tone": "neutral",
            "wantWhy": True,
        },
        "candidates": [
            {
                "articleId": 1001,
                "domain": "ai-infra",
                "score": 86,
                "keyFact": "上下文 1M",
                "title": "上下文涨到 1M",
                "source": "官方博客",
            }
        ],
    }


def test_compose_uses_pm_constraints_then_editor(client, monkeypatch):
    _patch(
        monkeypatch,
        "app.chains.compose",
        [
            {
                "quota": 1,
                "style": {
                    "maxHeadlineChars": 20,
                    "maxFactChars": 40,
                    "mustContainNumber": True,
                },
            },
            {
                "title": "12月1日 每日新闻",
                "quote": "看清变化再动手",
                "items": [
                    {
                        "articleId": 1001,
                        "rank": 1,
                        "domain": "ai-infra",
                        "headline": "上下文涨到 100 万",
                        "fact": "即日生效，定价下调 30%",
                        "why": "长文档成本更低",
                    }
                ],
            },
        ],
    )
    resp = client.post("/v1/compose", json=_compose_body(), headers=HEADERS)
    assert resp.status_code == 200

    data = resp.json()["data"]
    assert data["constraints"]["maxHeadlineChars"] == 20
    assert data["title"] == "12月1日 每日新闻"
    assert len(data["items"]) == 1
    assert data["items"][0]["rank"] == 1
    # 完全合规：不触发重写
    assert data["violations"] == []
    assert data["rewrites"] == 0
    assert data["tokens"]["total"] == 240  # 两次调用的用量相加


# ---------------------------------------------------------------- qa


def _qa_body() -> dict:
    return {
        "requestId": "r-3",
        "items": [
            {
                "itemRank": 1,
                "headline": "增长 40%",
                "fact": "本季增长 40%",
                "evidenceCandidates": [{"evidenceId": "e-1", "text": "本季度同比增长 30%。"}],
            }
        ],
    }


def test_qa_keeps_evidence_backed_block(client, monkeypatch):
    _patch(
        monkeypatch,
        "app.chains.qa",
        [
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
        ],
    )
    resp = client.post("/v1/qa", json=_qa_body(), headers=HEADERS)
    assert resp.status_code == 200

    issues = resp.json()["data"]["issues"]
    assert len(issues) == 1
    assert issues[0]["severity"] == "block"
    assert issues[0]["evidenceId"] == "e-1"


# ---------------------------------------------------------------- layout


def test_layout_is_pure_template(client):
    """排版不调模型：即使不给 LLM，也必须成功。"""
    resp = client.post(
        "/v1/layout",
        json={
            "requestId": "r-4",
            "date": "2026-12-01",
            "title": "12月1日 每日新闻",
            "quote": "看清变化再动手",
            "items": [
                {
                    "rank": 1,
                    "domain": "ai-infra",
                    "headline": "H1",
                    "fact": "30%",
                    "source": "官方",
                },
                {"rank": 2, "domain": "hardware", "headline": "H2", "fact": "2 纳秒"},
            ],
            "domainLabels": {"ai-infra": "AI 基建", "hardware": "硬件"},
            "shortVersion": False,
        },
        headers=HEADERS,
    )
    assert resp.status_code == 200

    data = resp.json()["data"]
    assert [section["label"] for section in data["sections"]] == ["AI 基建", "硬件"]
    assert data["header"]["title"] == "12月1日 每日新闻"
    assert data["shortVersion"] is False
