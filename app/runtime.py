from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from redis.asyncio import Redis

from app.config import Settings


@dataclass
class Runtime:
    settings: Settings
    redis: Redis
    store: Any
    arxiv: Any
    embedder: Any | None = None
    generator: Any | None = None
    queue: Any | None = None

