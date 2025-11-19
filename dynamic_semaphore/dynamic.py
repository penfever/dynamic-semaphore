from __future__ import annotations

import asyncio
from contextlib import AbstractAsyncContextManager
from typing import Callable


class DynamicSemaphore:
    """An asyncio-compatible semaphore whose capacity can be adjusted at runtime.

    The semaphore behaves similarly to :class:`asyncio.Semaphore` but exposes an
    ``set_limit`` coroutine that tightens or loosens the capacity without
    cancelling waiting coroutines. When the limit is reduced below the current
    number of acquired permits, new acquisitions will block until in-flight
    permits are released.
    """

    def __init__(self, initial_limit: int) -> None:
        if initial_limit < 0:
            raise ValueError("initial_limit must be non-negative")

        self._limit = initial_limit
        self._in_flight = 0
        self._condition = asyncio.Condition()

    @property
    def limit(self) -> int:
        return self._limit

    @property
    def in_flight(self) -> int:
        return self._in_flight

    @property
    def available(self) -> int:
        return max(self._limit - self._in_flight, 0)

    async def acquire(self, *, timeout: float | None = None) -> "Permit":
        await self._acquire(timeout=timeout)
        return Permit(self)

    async def _acquire(self, *, timeout: float | None) -> None:
        async with self._condition:
            if timeout is None:
                await self._condition.wait_for(self._can_acquire)
            else:
                await self._wait_with_timeout(timeout)

            self._in_flight += 1

    async def release(self) -> None:
        async with self._condition:
            if self._in_flight <= 0:
                raise RuntimeError("release called too many times")
            self._in_flight -= 1
            self._condition.notify_all()

    async def set_limit(self, new_limit: int) -> None:
        if new_limit < 0:
            raise ValueError("new_limit must be non-negative")

        async with self._condition:
            self._limit = new_limit
            self._condition.notify_all()

    def __repr__(self) -> str:  # pragma: no cover - trivial
        return f"DynamicSemaphore(limit={self._limit}, in_flight={self._in_flight})"

    def _can_acquire(self) -> bool:
        return self._in_flight < self._limit

    async def _wait_with_timeout(self, timeout: float) -> None:
        if timeout <= 0:
            if not self._can_acquire():
                raise asyncio.TimeoutError
            return

        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        while not self._can_acquire():
            remaining = deadline - loop.time()
            if remaining <= 0:
                raise asyncio.TimeoutError
            try:
                await asyncio.wait_for(self._condition.wait(), remaining)
            except asyncio.TimeoutError as exc:
                if not self._can_acquire():
                    raise exc


class Permit(AbstractAsyncContextManager["Permit"]):
    """Async context manager returned once a permit is acquired."""

    __slots__ = ("_semaphore", "_released", "_callbacks")

    def __init__(self, semaphore: DynamicSemaphore) -> None:
        self._semaphore = semaphore
        self._released = False
        self._callbacks: list[Callable[[], None]] = []

    async def __aenter__(self) -> "Permit":
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        await self.release()

    def add_exit_callback(self, callback: Callable[[], None]) -> None:
        if self._released:
            raise RuntimeError("permit already released")
        self._callbacks.append(callback)

    async def release(self) -> None:
        if self._released:
            return
        self._released = True
        try:
            while self._callbacks:
                callback = self._callbacks.pop()
                callback()
        finally:
            await self._semaphore.release()

    def __repr__(self) -> str:  # pragma: no cover - trivial
        status = "released" if self._released else "acquired"
        return f"Permit({status})"
