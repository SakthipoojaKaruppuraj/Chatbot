import os
import threading
import time
from collections import OrderedDict, deque
from typing import Callable

from fastapi import HTTPException, Request, status


class SlidingWindowRateLimiter:
    """
    Thread-safe, memory-bounded per-process sliding-window rate limiter.

    Note: Rate-limit counters are stored in memory per worker process.
    For multi-worker or multi-instance deployments, enforce shared limits
    at an API gateway or Redis store.
    """

    def __init__(self, max_keys: int = 10000):
        self.max_keys = max_keys
        self._buckets: OrderedDict[str, deque[float]] = OrderedDict()
        self._lock = threading.Lock()

    def check(self, key: str, limit: int, window_seconds: int) -> tuple[bool, int]:
        if limit <= 0 or window_seconds <= 0:
            return True, 0

        now = time.monotonic()
        cutoff = now - window_seconds

        with self._lock:
            bucket = self._buckets.get(key)
            if bucket is None:
                bucket = deque()
                self._buckets[key] = bucket
            else:
                self._buckets.move_to_end(key)

            while bucket and bucket[0] <= cutoff:
                bucket.popleft()

            while len(self._buckets) > self.max_keys:
                self._buckets.popitem(last=False)

            if len(bucket) >= limit:
                retry_after = max(1, int(window_seconds - (now - bucket[0])) + 1)
                return False, retry_after

            bucket.append(now)
            return True, 0

    def reset(self):
        with self._lock:
            self._buckets.clear()


_limiter = SlidingWindowRateLimiter()


def reset_rate_limiter():
    _limiter.reset()


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _is_enabled() -> bool:
    return os.getenv("RATE_LIMIT_ENABLED", "true").strip().lower() != "false"


def _client_identifier(request: Request) -> str:
    forwarded_for = request.headers.get("x-forwarded-for")
    if forwarded_for:
        first_hop = forwarded_for.split(",")[0].strip()
        if first_hop:
            return first_hop
    if request.client and request.client.host:
        return request.client.host
    return "unknown"


def rate_limit(
    scope: str,
    limit_env: str,
    default_limit: int,
    window_env: str,
    default_window: int,
    key_func: Callable[[Request], str] | None = None,
):
    def dependency(request: Request):
        if not _is_enabled():
            return

        limit = _env_int(limit_env, default_limit)
        window_seconds = _env_int(window_env, default_window)
        client_key = key_func(request) if key_func else _client_identifier(request)
        bucket_key = f"{scope}:{client_key}"

        allowed, retry_after = _limiter.check(
            bucket_key,
            limit=limit,
            window_seconds=window_seconds,
        )
        if not allowed:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Too many requests. Please try again later.",
                headers={"Retry-After": str(retry_after)},
            )

    return dependency
