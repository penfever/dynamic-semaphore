import asyncio
import time

import pytest

from dynamic_semaphore import (
    AIMDConfig,
    AIMDLimit,
    AdaptiveLimiter,
    DynamicSemaphore,
    Gradient2Limit,
    LimitAlgorithm,
    VegasConfig,
    VegasLimit,
)


@pytest.mark.asyncio
async def test_dynamic_semaphore_adjusts_limit_runtime():
    semaphore = DynamicSemaphore(initial_limit=2)

    async with await semaphore.acquire():
        async with await semaphore.acquire():
            await semaphore.set_limit(1)

            pending = asyncio.create_task(semaphore.acquire())
            await asyncio.sleep(0)
            assert not pending.done()

        await asyncio.sleep(0)
        assert not pending.done()

    await asyncio.sleep(0)
    assert pending.done()
    permit = await pending
    await permit.release()


@pytest.mark.asyncio
async def test_dynamic_semaphore_timeout():
    semaphore = DynamicSemaphore(initial_limit=0)
    with pytest.raises(asyncio.TimeoutError):
        await semaphore.acquire(timeout=0.05)


class DummyAlgorithm(LimitAlgorithm):
    def __init__(self) -> None:
        super().__init__(initial_limit=2)
        self.samples: list[tuple[int, int, bool]] = []

    def _update(self, start_ns: int, rtt_ns: int, inflight: int, did_drop: bool) -> int:
        self.samples.append((rtt_ns, inflight, did_drop))
        return 3 if not did_drop else 1


@pytest.mark.asyncio
async def test_adaptive_limiter_records_samples():
    loop = asyncio.get_running_loop()
    algorithm = DummyAlgorithm()
    limiter = AdaptiveLimiter(algorithm, loop=loop)

    reservation = await limiter.acquire()
    async with reservation:
        reservation.mark_success()
        await asyncio.sleep(0)  # ensure some elapsed time

    # Allow limit change coroutine to run
    await asyncio.sleep(0)
    assert algorithm.samples
    rtt_ns, inflight, dropped = algorithm.samples[0]
    assert rtt_ns > 0
    assert inflight >= 1
    assert not dropped
    assert limiter.limit == 3


def test_vegas_limit_increase_and_decrease():
    config = VegasConfig(initial_limit=10, max_concurrency=100)
    algo = VegasLimit(config)

    # initialize baseline
    algo.on_sample(0, int(1e6), inflight=10, did_drop=False)
    # Slight queue -> increase
    algo.on_sample(0, int(1.2e6), inflight=12, did_drop=False)
    increased_limit = algo.get_limit()
    assert increased_limit >= 10

    # High latency triggers decrease
    algo.on_sample(0, int(5e6), inflight=12, did_drop=False)
    decreased_limit = algo.get_limit()
    assert decreased_limit <= increased_limit


def test_aimd_limit_backoff():
    config = AIMDConfig(initial_limit=20, min_limit=5, max_limit=50, backoff_ratio=0.8, timeout_sec=0.1)
    algo = AIMDLimit(config)

    # Sustained traffic to increase limit
    algo.on_sample(0, int(5e7), inflight=20, did_drop=False)
    increased = algo.get_limit()
    assert increased >= 20

    # Drop should reduce limit
    algo.on_sample(0, int(5e7), inflight=25, did_drop=True)
    assert algo.get_limit() <= increased
