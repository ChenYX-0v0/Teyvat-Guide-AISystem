"""依赖注入。"""

from fastapi import Request

from app.core.settings import Settings
from app.store.prompt_store import PromptStoreService


def get_app_settings(request: Request) -> Settings:
    return request.app.state.settings


def get_prompt_store(request: Request) -> PromptStoreService:
    return request.app.state.prompt_store
