"""健康检查：GET /health（无需鉴权，供业务服与探针使用）。

`extras` 里回显的是「部署的是哪套配置」，方便业务服一眼确认自己连对了服务，
不需要去看日志。**不要在这里回显任何密钥**。
"""

from fastapi import APIRouter, Request

from app import __version__
from app.chains.assembly import (
    SCENE_COMPOSE_EDITOR,
    SCENE_COMPOSE_PM,
    SCENE_QA,
    SCENE_SCORE,
)
from app.core.envelope import ok
from app.llm.profiles import PROFILES

router = APIRouter(tags=["health"])


@router.get("/health")
async def health(request: Request) -> dict:
    settings = request.app.state.settings
    return ok(
        {
            "status": "up",
            "version": __version__,
            "extras": {
                "model": settings.llm_model,
                "defaultProfile": settings.llm_default_profile,
                "promptStoreMode": settings.prompt_store_mode,
                # 四个场景 key：业务服据此确认提示词版本已对齐（缺哪个一目了然）
                "scenes": [SCENE_SCORE, SCENE_COMPOSE_PM, SCENE_COMPOSE_EDITOR, SCENE_QA],
                "profiles": sorted(PROFILES),
            },
        }
    )
