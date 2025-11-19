from __future__ import annotations

import asyncio
import time
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass
from typing import Optional

from .dynamic import DynamicSemaphore, Permit
from .limits import LimitAlgorithm


@dataclass(slots=True)
class ReservationStats:
    start_ns: int
    inflight_at_acquire: int


class Reservation(AbstractAsyncContextManager["Reservation"]):
    """Context manager returned from :meth:`AdaptiveLimiter.acquire`."""

    __slots__ = ("_limiter", "_permit", "_stats", "_state", "_closed")

    def __init__(
        self,
        limiter: "AdaptiveLimiter",
        permit: Permit,
        stats: ReservationStats,
    ) -> None:
        self._limiter = limiter
        self._permit = permit
        self._stats = stats
        self._state: str | None = None  # success | dropped | ignore
        self._closed = False

    async def __aenter__(self) -> "Reservation":
        await self._permit.__aenter__()
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        if self._closed:
            return

        try:
            if self._state == "ignore":
                await self._limiter._finish(self, dropped=None)
            elif self._state == "dropped" or exc_type is not None:
                await self._limiter._finish(self, dropped=True)
            else:
                await self._limiter._finish(self, dropped=False)
        finally:
            self._closed = True

    def mark_success(self) -> None:
        """Explicitly mark the reservation as successful."""
        self._state = "success"

    def mark_dropped(self) -> None:
        """Mark the reservation as dropped/failed."""
        self._state = "dropped"

    def mark_ignore(self) -> None:
        """Release the permit without providing a latency sample."""
        self._state = "ignore"

    @property
    def stats(self) -> ReservationStats:
        return self._stats

    def __repr__(self) -> str:  # pragma: no cover - trivial
        state = self._state or "pending"
        return f"Reservation(state={state}, inflight={self._stats.inflight_at_acquire})"


class AdaptiveLimiter:
    """Coordinates a limit algorithm with a dynamic semaphore."""

    def __init__(
        self,
        algorithm: LimitAlgorithm,
        *,
        loop: Optional[asyncio.AbstractEventLoop] = None,
    ) -> None:
        self._algorithm = algorithm
        self._loop = loop or asyncio.get_event_loop()
        self._semaphore = DynamicSemaphore(initial_limit=algorithm.get_limit())
        self._inflight = 0

        self._algorithm.notify_on_change(self._on_limit_change)

    async def acquire(self, *, timeout: float | None = None) -> Reservation:
        permit = await self._semaphore.acquire(timeout=timeout)
        self._inflight += 1
        stats = ReservationStats(
            start_ns=time.monotonic_ns(),
            inflight_at_acquire=self._inflight,
        )
        return Reservation(self, permit, stats)

    async def _finish(self, reservation: Reservation, dropped: bool | None) -> None:
        try:
            if dropped is not None:
                now_ns = time.monotonic_ns()
                elapsed = now_ns - reservation.stats.start_ns
                inflight = reservation.stats.inflight_at_acquire
                self._algorithm.on_sample(reservation.stats.start_ns, elapsed, inflight, dropped)
        finally:
            self._inflight -= 1
            await reservation._permit.release()

    def _on_limit_change(self, new_limit: int) -> None:
        # Apply the change asynchronously to avoid deadlocks while holding algorithm locks.
        async def _apply() -> None:
            await self._semaphore.set_limit(new_limit)

        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            asyncio.run_coroutine_threadsafe(_apply(), self._loop)
        else:
            if loop is self._loop:
                asyncio.create_task(_apply())
            else:
                asyncio.run_coroutine_threadsafe(_apply(), self._loop)

    @property
    def limit(self) -> int:
        return self._algorithm.get_limit()

    @property
    def inflight(self) -> int:
        return self._inflight
