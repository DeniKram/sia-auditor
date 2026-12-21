"""Minimal async JSON-RPC client with rate limiting and retries."""
import asyncio
import random

import httpx

RETRYABLE_CODES = {-32005, -32429, 429, -32603}


class RPCError(Exception):
    """Non-retryable error returned by the RPC node."""


class RPC:
    def __init__(self, url: str, concurrency: int = 8, rps: float = 8.0):
        self.url = url
        self.sem = asyncio.Semaphore(concurrency)
        self.client = httpx.AsyncClient(timeout=30)
        self.min_interval = 1.0 / rps
        self._lock = asyncio.Lock()
        self._last = 0.0

    async def _throttle(self) -> None:
        async with self._lock:
            loop = asyncio.get_running_loop()
            wait = self._last + self.min_interval - loop.time()
            if wait > 0:
                await asyncio.sleep(wait)
            self._last = loop.time()

    async def call(self, method: str, params: list, retries: int = 6):
        payload = {"jsonrpc": "2.0", "id": 1, "method": method, "params": params}
        last_err: Exception | None = None
        for attempt in range(retries):
            async with self.sem:
                await self._throttle()
                try:
                    resp = await self.client.post(self.url, json=payload)
                    if resp.status_code == 429 or resp.status_code >= 500:
                        raise RuntimeError(f"HTTP {resp.status_code}")
                    resp.raise_for_status()
                    data = resp.json()
                    if "error" in data:
                        err = data["error"]
                        if err.get("code") in RETRYABLE_CODES:
                            raise RuntimeError(err)
                        raise RPCError(err)
                    return data["result"]
                except RPCError:
                    raise
                except Exception as e:  # network errors, rate limits
                    last_err = e
            await asyncio.sleep(min(30.0, 2**attempt + random.random()))
        raise RuntimeError(f"{method} failed after {retries} attempts: {last_err}")

    async def close(self) -> None:
        await self.client.aclose()
