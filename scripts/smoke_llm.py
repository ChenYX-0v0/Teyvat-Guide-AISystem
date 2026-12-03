"""上游模型连通性自检（只用标准库，不依赖 venv）。

用途：换 key / 换 base_url / 换模型 / 上到 ECS 之后，先跑这个确认「能调通」，
再去起服务。它不读服务配置类，只读 .env，避免把 pydantic 装好才能测。

    python scripts/smoke_llm.py              # 普通对话
    python scripts/smoke_llm.py --thinking   # 顺带验证思考参数是否被接受
    python scripts/smoke_llm.py --json       # 顺带验证 JSON 输出模式
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request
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


def call(env: dict[str, str], *, thinking: bool | None, want_json: bool) -> dict:
    base = env.get("DEEPSEEK_BASE_URL", "").rstrip("/")
    key = env.get("DEEPSEEK_API_KEY", "")
    model = env.get("LLM_MODEL", "")
    if not (base and key and model):
        raise SystemExit("缺少 DEEPSEEK_BASE_URL / DEEPSEEK_API_KEY / LLM_MODEL")

    payload: dict = {
        "model": model,
        "messages": [{"role": "user", "content": "用一句话回答：1+1 等于几？"}],
        "max_tokens": 64,
        "temperature": 0,
    }
    if thinking is not None:
        payload["enable_thinking"] = thinking
    if want_json:
        payload["response_format"] = {"type": "json_object"}
        payload["messages"] = [
            {"role": "user", "content": '只输出 JSON：{"ok": true}'}
        ]

    req = urllib.request.Request(
        f"{base}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", "replace")
        raise SystemExit(f"HTTP {exc.code}: {body[:600]}") from None
    except urllib.error.URLError as exc:
        raise SystemExit(f"网络不可达：{exc.reason}") from None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="上游模型连通性自检")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--thinking", dest="thinking", action="store_true", default=None)
    group.add_argument("--no-thinking", dest="thinking", action="store_false")
    parser.add_argument("--json", dest="want_json", action="store_true")
    args = parser.parse_args(argv)

    env = load_env(ROOT / ".env")
    print(f"base_url = {env.get('DEEPSEEK_BASE_URL', '')}")
    print(f"model    = {env.get('LLM_MODEL', '')}")
    print(f"api_key  = {'已配置' if env.get('DEEPSEEK_API_KEY') else '缺失'}")

    data = call(env, thinking=args.thinking, want_json=args.want_json)
    choice = (data.get("choices") or [{}])[0]
    message = choice.get("message") or {}
    content = (message.get("content") or "").strip()
    print(f"status   = ok, echoed model = {data.get('model')}")
    print(f"usage    = {data.get('usage')}")
    print(f"content  = {content[:200]}")
    if not content:
        print("⚠️ 返回内容为空，检查是否命中了思考模式或 max_tokens 过小", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
