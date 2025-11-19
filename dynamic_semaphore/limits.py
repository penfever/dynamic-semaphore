from __future__ import annotations

import math
import random
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Callable


class LimitAlgorithm(ABC):
    """Algorithm that estimates an optimal concurrency limit from latency samples."""

    def __init__(self, initial_limit: int) -> None:
        if initial_limit <= 0:
            raise ValueError("initial_limit must be positive")
        self._limit = initial_limit
        self._listeners: list[Callable[[int], None]] = []

    def get_limit(self) -> int:
        return self._limit

    def notify_on_change(self, callback: Callable[[int], None]) -> None:
        self._listeners.append(callback)

    def on_sample(
        self,
        start_ns: int,
        rtt_ns: int,
        inflight: int,
        did_drop: bool,
    ) -> None:
        new_limit = self._update(start_ns, rtt_ns, inflight, did_drop)
        if new_limit != self._limit:
            self._limit = new_limit
            for listener in self._listeners:
                listener(new_limit)

    @abstractmethod
    def _update(
        self,
        start_ns: int,
        rtt_ns: int,
        inflight: int,
        did_drop: bool,
    ) -> int:
        ...


class ExpAvgMeasurement:
    """Exponential moving average with warm-up."""

    def __init__(self, window: int, warmup_window: int) -> None:
        if window <= 0:
            raise ValueError("window must be positive")
        if warmup_window < 0:
            raise ValueError("warmup_window must be non-negative")

        self._window = window
        self._warmup_window = warmup_window
        self._value = 0.0
        self._count = 0
        self._sum = 0.0

    def add(self, sample: float) -> float:
        if self._count < self._warmup_window:
            self._count += 1
            self._sum += sample
            self._value = self._sum / self._count
        else:
            factor = 2.0 / (self._window + 1)
            self._value = self._value * (1 - factor) + sample * factor
        return self._value

    def update(self, operation: Callable[[float], float]) -> None:
        self._value = operation(self._value)

    @property
    def value(self) -> float:
        return self._value


@dataclass(slots=True)
class Gradient2Config:
    initial_limit: int = 20
    min_limit: int = 10
    max_concurrency: int = 200
    smoothing: float = 0.2
    queue_size: int | Callable[[int], int] = 4
    long_window: int = 600
    rtt_tolerance: float = 1.5

    def __post_init__(self) -> None:
        if not (0.0 <= self.smoothing <= 1.0):
            raise ValueError("smoothing must be within [0, 1]")
        if self.min_limit <= 0:
            raise ValueError("min_limit must be positive")
        if self.max_concurrency <= 0:
            raise ValueError("max_concurrency must be positive")
        if self.initial_limit <= 0:
            raise ValueError("initial_limit must be positive")
        if self.rtt_tolerance < 1.0:
            raise ValueError("rtt_tolerance must be at least 1.0")


class Gradient2Limit(LimitAlgorithm):
    """Latency gradient based concurrency controller.

    This is a Python port of the Gradient² limiter described in Netflix's
    concurrency-limits project. It tracks a short-term RTT sample alongside a
    long-term exponentially smoothed baseline and adjusts the limit based on the
    ratio between them.
    """

    def __init__(self, config: Gradient2Config | None = None) -> None:
        self._config = config or Gradient2Config()
        super().__init__(initial_limit=self._config.initial_limit)

        self._estimated_limit = float(self._config.initial_limit)
        self._last_rtt_ns = 0.0
        self._long_rtt = ExpAvgMeasurement(self._config.long_window, warmup_window=10)

    def _update(
        self,
        start_ns: int,
        rtt_ns: int,
        inflight: int,
        did_drop: bool,
    ) -> int:
        del start_ns  # unused but kept for API parity
        if rtt_ns <= 0:
            return int(self._estimated_limit)

        self._last_rtt_ns = float(rtt_ns)
        short_rtt = float(rtt_ns)
        long_rtt = self._long_rtt.add(short_rtt)

        # Accelerate recovery when the long-term RTT drifts well above the short-term RTT.
        if long_rtt / short_rtt > 2.0:
            self._long_rtt.update(lambda current: current * 0.95)
            long_rtt = self._long_rtt.value

        estimated = self._estimated_limit

        # If the system is app-limited we keep the current limit.
        if inflight < estimated / 2:
            return int(round(estimated))

        gradient = max(0.5, min(1.0, self._config.rtt_tolerance * long_rtt / short_rtt))

        queue_spec = self._config.queue_size
        queue_size = float(queue_spec(int(round(estimated)))) if callable(queue_spec) else float(queue_spec)

        new_limit = estimated * gradient + queue_size
        new_limit = estimated * (1 - self._config.smoothing) + new_limit * self._config.smoothing
        new_limit = max(self._config.min_limit, min(self._config.max_concurrency, new_limit))

        self._estimated_limit = new_limit
        return int(round(new_limit))

    @property
    def last_rtt_ns(self) -> float:
        return self._last_rtt_ns

    @property
    def baseline_rtt_ns(self) -> float:
        return self._long_rtt.value


def _log10_int(value: int) -> int:
    if value <= 0:
        return 1
    return max(1, int(math.log10(value)))


@dataclass(slots=True)
class VegasConfig:
    initial_limit: int = 20
    max_concurrency: int = 1000
    smoothing: float = 1.0
    alpha_function: Callable[[int], int] = field(
        default_factory=lambda: (lambda limit: 3 * _log10_int(limit))
    )
    beta_function: Callable[[int], int] = field(
        default_factory=lambda: (lambda limit: 6 * _log10_int(limit))
    )
    threshold_function: Callable[[int], int] = field(
        default_factory=lambda: (lambda limit: _log10_int(limit))
    )
    increase_function: Callable[[float], float] = field(
        default_factory=lambda: (lambda limit: limit + _log10_int(int(limit)))
    )
    decrease_function: Callable[[float], float] = field(
        default_factory=lambda: (lambda limit: max(1.0, limit - _log10_int(int(limit))))
    )
    probe_multiplier: int = 30

    def __post_init__(self) -> None:
        if self.initial_limit <= 0:
            raise ValueError("initial_limit must be positive")
        if self.max_concurrency <= 0:
            raise ValueError("max_concurrency must be positive")
        if self.probe_multiplier <= 0:
            raise ValueError("probe_multiplier must be positive")
        if not (0.0 <= self.smoothing <= 1.0):
            raise ValueError("smoothing must be within [0, 1]")


class VegasLimit(LimitAlgorithm):
    def __init__(self, config: VegasConfig | None = None) -> None:
        self._config = config or VegasConfig()
        super().__init__(initial_limit=self._config.initial_limit)

        self._estimated_limit = float(self._config.initial_limit)
        self._max_limit = self._config.max_concurrency
        self._rtt_noload_ns = 0.0
        self._probe_count = 0
        self._probe_jitter = 0.0
        self._reset_probe_jitter()

    def _reset_probe_jitter(self) -> None:
        self._probe_jitter = random.uniform(0.5, 1.0)

    def _should_probe(self) -> bool:
        return (
            self._probe_jitter * self._config.probe_multiplier * self._estimated_limit
            <= self._probe_count
        )

    def _update(
        self,
        start_ns: int,
        rtt_ns: int,
        inflight: int,
        did_drop: bool,
    ) -> int:
        del start_ns
        if rtt_ns <= 0:
            return int(round(self._estimated_limit))

        self._probe_count += 1
        if self._should_probe():
            self._reset_probe_jitter()
            self._probe_count = 0
            self._rtt_noload_ns = float(rtt_ns)
            return int(round(self._estimated_limit))

        if self._rtt_noload_ns == 0 or rtt_ns < self._rtt_noload_ns:
            self._rtt_noload_ns = float(rtt_ns)
            return int(round(self._estimated_limit))

        queue_size = self._estimate_queue_size(rtt_ns)

        new_limit = self._estimated_limit
        if did_drop:
            new_limit = self._config.decrease_function(new_limit)
        elif inflight * 2 < self._estimated_limit:
            return int(round(self._estimated_limit))
        else:
            alpha = max(1, self._config.alpha_function(int(self._estimated_limit)))
            beta = max(alpha + 1, self._config.beta_function(int(self._estimated_limit)))
            threshold = max(1, self._config.threshold_function(int(self._estimated_limit)))

            if queue_size <= threshold:
                new_limit = new_limit + beta
            elif queue_size < alpha:
                new_limit = self._config.increase_function(new_limit)
            elif queue_size > beta:
                new_limit = self._config.decrease_function(new_limit)
            else:
                return int(round(self._estimated_limit))

        new_limit = max(1.0, min(self._max_limit, new_limit))
        new_limit = (
            (1 - self._config.smoothing) * self._estimated_limit
            + self._config.smoothing * new_limit
        )
        self._estimated_limit = new_limit
        return int(round(new_limit))

    def _estimate_queue_size(self, rtt_ns: int) -> int:
        if self._rtt_noload_ns <= 0:
            return 0
        ratio = 1 - (self._rtt_noload_ns / float(rtt_ns))
        if ratio <= 0:
            return 0
        return int(math.ceil(self._estimated_limit * ratio))

    @property
    def baseline_rtt_ns(self) -> float:
        return self._rtt_noload_ns


@dataclass(slots=True)
class AIMDConfig:
    initial_limit: int = 20
    min_limit: int = 10
    max_limit: int = 200
    backoff_ratio: float = 0.9
    timeout_sec: float = 5.0

    def __post_init__(self) -> None:
        if not (0.0 < self.backoff_ratio < 1.0):
            raise ValueError("backoff_ratio must be in (0, 1)")
        if self.backoff_ratio < 0.5:
            raise ValueError("backoff_ratio must be >= 0.5")
        if self.initial_limit <= 0:
            raise ValueError("initial_limit must be positive")
        if self.min_limit <= 0:
            raise ValueError("min_limit must be positive")
        if self.max_limit <= 0:
            raise ValueError("max_limit must be positive")
        if self.timeout_sec <= 0:
            raise ValueError("timeout_sec must be positive")


class AIMDLimit(LimitAlgorithm):
    def __init__(self, config: AIMDConfig | None = None) -> None:
        self._config = config or AIMDConfig()
        super().__init__(initial_limit=self._config.initial_limit)
        self._timeout_ns = int(self._config.timeout_sec * 1e9)

    def _update(
        self,
        start_ns: int,
        rtt_ns: int,
        inflight: int,
        did_drop: bool,
    ) -> int:
        del start_ns
        current = self.get_limit()
        if did_drop or (rtt_ns > 0 and rtt_ns > self._timeout_ns):
            current = int(current * self._config.backoff_ratio)
        elif inflight * 2 >= current:
            current += 1

        current = max(self._config.min_limit, min(self._config.max_limit, current))
        return current
