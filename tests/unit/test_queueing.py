import asyncio

import pytest

from infermesh.auth import Priority
from infermesh.config import PerPriority, QueueConfig
from infermesh.queueing import Gate, QueueFull, Slot


def _gate(slots: int = 1, max_wait: float = 5, capacity: int = 100) -> Gate:
    cap = PerPriority(high=capacity, normal=capacity, low=capacity)
    return Gate(slots, QueueConfig(capacity=cap, max_wait=max_wait))


async def test_weighted_order_5_3_1() -> None:
    gate, order = _gate(), []

    async def worker(priority: Priority) -> None:
        await gate.acquire(priority)
        order.append(priority)
        gate.release(0)

    await gate.acquire("normal")  # occupy the only slot so everyone else queues
    tasks = [asyncio.create_task(worker(p)) for p in ("low", "normal", "high") for _ in range(10)]
    await asyncio.sleep(0)
    gate.release(0)
    await asyncio.gather(*tasks)
    first_nine = order[:9]
    assert [first_nine.count(p) for p in ("high", "normal", "low")] == [5, 3, 1]
    assert len(order) == 30  # low priority is slow, not starved


async def test_never_more_than_slots_at_once() -> None:
    gate, active, peak = _gate(slots=3), 0, 0

    async def worker() -> None:
        nonlocal active, peak
        await gate.acquire("normal")
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0.001)
        active -= 1
        gate.release(0.001)

    await asyncio.gather(*(worker() for _ in range(50)))
    assert peak == 3


async def test_full_queue_rejects_with_estimate() -> None:
    gate = _gate(capacity=1)
    await gate.acquire("normal")
    waiting = asyncio.create_task(gate.acquire("normal"))
    await asyncio.sleep(0)
    with pytest.raises(QueueFull) as ei:
        await gate.acquire("normal")
    assert ei.value.retry_after == pytest.approx(2.0)  # 2 ahead x 1 s / 1 slot
    gate.release(0)
    await waiting


async def test_timeout_and_cancellation_leak_nothing() -> None:
    gate = _gate(max_wait=0.01)
    await gate.acquire("normal")
    with pytest.raises(TimeoutError):
        await gate.acquire("high")
    cancelled = asyncio.create_task(gate.acquire("high"))
    await asyncio.sleep(0)
    cancelled.cancel()
    with pytest.raises(asyncio.CancelledError):
        await cancelled
    assert gate.depth == 0
    gate.release(0)
    await asyncio.wait_for(gate.acquire("low"), 0.1)  # the slot is available again


async def test_slot_granted_to_a_request_cancelled_in_the_same_tick_is_passed_on() -> None:
    gate = _gate()
    await gate.acquire("normal")
    loser = asyncio.create_task(gate.acquire("high"))
    winner = asyncio.create_task(gate.acquire("low"))
    await asyncio.sleep(0)
    gate.release(0)  # hands the slot to `loser`...
    loser.cancel()  # ...which is cancelled before it can use it
    await asyncio.wait_for(winner, 0.1)


async def test_slot_release_is_idempotent() -> None:
    gate = _gate()
    await gate.acquire("normal")
    slot = Slot(gate)
    slot.release()
    slot.release()
    await gate.acquire("normal")
    waiting = asyncio.create_task(gate.acquire("normal"))
    await asyncio.sleep(0.01)
    assert not waiting.done()  # a double release would have created a second slot
    waiting.cancel()
