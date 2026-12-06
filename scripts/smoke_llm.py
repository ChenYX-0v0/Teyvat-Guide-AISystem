"""上游模型连通性自检（只用标准库，不依赖 venv）。

用途：换 key / 换 base_url / 换模型 / 上到 ECS 之后，先跑这个确认「能调通」，
再去起服务。它不读服务配置类，只读 .env，避免把 pydantic 装好才能测。

双供应商：千问、DeepSeek **各测一遍**，一家挂了另一家仍算通过（这正是容灾要的效果）。
只配了其中一家时，另一家直接跳过。

    python scripts/smoke_llm.py              # 普通对话
    python scripts/smoke_llm.py --thinking   # 顺带验证思考参数形态是否被接受
    python scripts/smoke_llm.py --json       # 顺带验证 JSON 输出模式
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_env(path: Path) -> dict[str, str]:
    data: dict[str, str] = {}
    if not path.exists():
        return data
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        data[key.strip()] = value.strip()
    return data


@dataclass(frozen=True)
class Endpoint:
    name: str
    base: str
    key: str
    model: str
    style: str  # qwen | deepseek —— 决定思考参数的形态


def endpoints_of(env: dict[str, str]) -> list[Endpoint]:
    fallback_model = env.get("LLM_MODEL", "")
    found: list[Endpoint] = []

    qw_base = env.get("QIANWEN_BASE_URL", "").rstrip("/")
    qw_key = env.get("QIANWEN_API_KEY", "")
    if qw_base and qw_key:
        found.append(
            Endpoint(
                name="qianwen",
                base=qw_base,
                key=qw_key,
                model=env.get("QIANWEN_LLM_MODEL") or fallback_model,
                style="qwen",
            )
        )

    ds_base = env.get("DEEPSEEK_BASE_URL", "").rstrip("/")
    ds_key = env.get("DEEPSEEK_API_KEY", "")
    if ds_base and ds_key:
        found.append(
            Endpoint(
                name="deepseek",
                base=ds_base,
                key=ds_key,
                model=env.get("DEEPSEEK_LLM_MODEL") or fallback_model,
                style="deepseek",
            )
        )
    return found


def call(ep: Endpoint, *, thinking: bool | None, want_json: bool) -> dict:
    if not ep.model:
        raise SystemExit(
            f"[{ep.name}] 缺模型名：配 QIANWEN_LLM_MODEL / DEEPSEEK_LLM_MODEL 或 LLM_MODEL"
        )

    payload: dict = {
        "model": ep.model,
        "messages": [{"role": "user", "content": "用一句话回答：1+1 等于几？"}],
        "max_tokens": 64,
        "temperature": 0,
    }
    if thinking is not None:
        # 两家参数形态不同，发错会被 400 或静默忽略
        if ep.style == "qwen":
            payload["enable_thinking"] = thinking
        else:
            payload["thinking"] = {"type": "enabled" if thinking else "disabled"}
    if want_json:
        payload["response_format"] = {"type": "json_object"}
        payload["messages"] = [{"role": "user", "content": '只输出 JSON：{"ok": true}'}]

    req = urllib.request.Request(
        f"{ep.base}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {ep.key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", "replace")
        raise SystemExit(f"[{ep.name}] HTTP {exc.code}: {body[:400]}") from None
    except urllib.error.URLError as exc:
        raise SystemExit(f"[{ep.name}] 网络不可达：{exc.reason}") from None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="上游模型连通性自检")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--thinking", dest="thinking", action="store_true", default=None)
    group.add_argument("--no-thinking", dest="thinking", action="store_false")
    parser.add_argument("--json", dest="want_json", action="store_true")
    args = parser.parse_args(argv)

    env = load_env(ROOT / ".env")
    endpoints = endpoints_of(env)
    if not endpoints:
        print("未找到可用端点：QIANWEN_* 与 DEEPSEEK_* 都没配齐（key + base_url）", file=sys.stderr)
        return 1

    failures: list[str] = []
    for ep in endpoints:
        print(f"\n=== {ep.name} ===")
        print(f"base_url = {ep.base}")
        print(f"model    = {ep.model}")
        print(f"api_key  = {'已配置' if ep.key else '缺失'}")
        try:
            data = call(ep, thinking=args.thinking, want_json=args.want_json)
        except SystemExit as exc:
            print(f"结果     = FAILED  {exc}", file=sys.stderr)
            failures.append(ep.name)
            continue

        choice = (data.get("choices") or [{}])[0]
        content = ((choice.get("message") or {}).get("content") or "").strip()
        print(f"结果     = ok, echoed model = {data.get('model')}")
        print(f"usage    = {data.get('usage')}")
        print(f"content  = {content[:200]}")
        if not content:
            print("⚠️ 返回内容为空，检查是否命中思考模式或 max_tokens 过小", file=sys.stderr)
            failures.append(ep.name)

    ok = [ep.name for ep in endpoints if ep.name not in failures]
    print(f"\n汇总：可用 {ok or '无'}；失败 {failures or '无'}")
    # 至少一家可用就算通过 —— 双供应商的意义就在于「一家挂了服务还活着」
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
