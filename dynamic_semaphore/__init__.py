"""
Adaptive concurrency primitives inspired by Netflix's concurrency-limits.

This package provides:

* :class:`DynamicSemaphore` – an asyncio-compatible semaphore whose capacity can
  be adjusted at runtime without cancelling waiters.
* :class:`Gradient2Limit` – a latency-sensitive limit algorithm that mirrors the
  behaviour of the Gradient² limiter from concurrency-limits.
* :class:`AdaptiveLimiter` – a high-level helper that couples a limit algorithm
  with the dynamic semaphore to provide ``async with`` ergonomics.
"""

from .dynamic import DynamicSemaphore
from .limits import (
    AIMDConfig,
    AIMDLimit,
    Gradient2Config,
    Gradient2Limit,
    LimitAlgorithm,
    VegasConfig,
    VegasLimit,
)
from .limiter import AdaptiveLimiter, Reservation

__all__ = [
    "AIMDConfig",
    "AIMDLimit",
    "AdaptiveLimiter",
    "DynamicSemaphore",
    "Gradient2Config",
    "Gradient2Limit",
    "LimitAlgorithm",
    "Reservation",
    "VegasConfig",
    "VegasLimit",
]
