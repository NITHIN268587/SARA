from __future__ import annotations

import asyncio
import json
from collections import defaultdict
from collections.abc import AsyncIterator
from typing import Any

from redis.asyncio import Redis
from redis.exceptions import RedisError

from sara.core.config import Settings, get_settings
from sara.core.logging import get_logger

logger = get_logger(__name__)


class EventBus:
    """Pub/Sub event bus backed by Redis with an async in-memory fallback."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._redis: Redis | None = None
        self._subscribers: dict[str, set[asyncio.Queue[dict[str, Any]]]] = defaultdict(set)
        self._mode: str = "in-memory"

    @property
    def mode(self) -> str:
        """Return active backend mode ('redis' or 'in-memory')."""
        return self._mode

    async def connect(self) -> None:
        """Attempt Redis connection; fall back to in-memory bus if configured."""
        if self.settings.sara_use_inmemory_bus_fallback:
            try:
                client = Redis.from_url(self.settings.sara_redis_url, decode_responses=True)
                await client.ping()
                self._redis = client
                self._mode = "redis"
            except (RedisError, OSError):
                self._redis = None
                self._mode = "in-memory"
                logger.info("event_bus_fallback", mode="in-memory")
            return

        client = Redis.from_url(self.settings.sara_redis_url, decode_responses=True)
        await client.ping()
        self._redis = client
        self._mode = "redis"

    async def publish(self, channel: str, event: dict[str, Any]) -> None:
        """Publish a structured event dictionary to a channel."""
        if self._redis is not None:
            await self._redis.publish(channel, json.dumps(event))
            return

        for queue in list(self._subscribers[channel]):
            await queue.put(event)

    async def subscribe(self, channel: str) -> AsyncIterator[dict[str, Any]]:
        """Yield events published to the given channel."""
        if self._redis is not None:
            pubsub = self._redis.pubsub()
            await pubsub.subscribe(channel)
            try:
                async for message in pubsub.listen():
                    if message.get("type") == "message":
                        yield json.loads(message["data"])
            finally:
                await pubsub.unsubscribe(channel)
                await pubsub.close()
            return

        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self._subscribers[channel].add(queue)
        try:
            while True:
                yield await queue.get()
        finally:
            self._subscribers[channel].discard(queue)

    async def health_check(self) -> dict[str, str]:
        """Report bus connectivity status."""
        if self._redis is not None:
            try:
                await self._redis.ping()
                return {"status": "ok", "mode": "redis"}
            except (RedisError, OSError):
                return {"status": "degraded", "mode": "redis"}
        return {"status": "ok", "mode": "in-memory"}

    async def close(self) -> None:
        """Close Redis client if connected."""
        if self._redis is not None:
            await self._redis.close()
            self._redis = None
