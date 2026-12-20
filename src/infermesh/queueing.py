"""Per-provider concurrency limit with a bounded, weighted priority waiting room."""

import asyncio
import time
from collections import deque
from collections.abc import Callable

from infermesh.auth import Priority
from infermesh.config import QueueConfig

PRIORITIES: tuple[Priority, ...] = ("high", "normal", "low")


class QueueFull(Exception):
    def __init__(self, retry_after: float) -> None:
        super().__init__("queue full")
        self.retry_after = retry_after


class Gate:
    """Like asyncio.Semaphore, but waiters have priorities and their number is bounded.

    Each request waits inside its own coroutine (on a Future) instead of being handed to
    worker tasks. Cancelling the request therefore takes it out of the queue, and
    streaming needs no extra plumbing. Everything between two awaits runs without
    interruption on the event loop, so no lock is needed.
    """

    def __init__(
        self,
        slots: int,
        config: QueueConfig,
        on_depth: Callable[[Priority, int], None] = lambda priority, change: None,
    ) -> None:
        self._on_depth = on_depth
        self._slots = slots
        self._free = slots
        self._config = config
        self._waiting: dict[Priority, deque[asyncio.Future[None]]] = {
            p: deque() for p in PRIORITIES
        }
        self._credit: dict[Priority, int] = dict.fromkeys(PRIORITIES, 0)
        self._avg_hold = 1.0  # moving average of how long a slot is held, in seconds

    @property
    def depth(self) -> int:
        return sum(len(q) for q in self._waiting.values())

    async def acquire(self, priority: Priority) -> None:
        if self._free > 0:  # free slots and waiters never exist at the same time
            self._free -= 1
            return
        queue = self._waiting[priority]
        if len(queue) >= getattr(self._config.capacity, priority):
            raise QueueFull(self.estimated_wait())
        turn: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        queue.append(turn)
        self._on_depth(priority, +1)
        try:
            async with asyncio.timeout(self._config.max_wait):
                await turn
        except BaseException:
            if turn.done() and not turn.cancelled():
                self._hand_over()  # we were given the slot just as we gave up: pass it on
            elif turn in queue:
                queue.remove(turn)
            raise
        finally:
            self._on_depth(priority, -1)

    def release(self, held_for: float) -> None:
        self._avg_hold += 0.1 * (held_for - self._avg_hold)
        self._hand_over()

    def _hand_over(self) -> None:
        while (turn := self._next()) is not None:
            if not turn.done():  # skip requests that were cancelled while waiting
                turn.set_result(None)
                return
        self._free += 1

    def _next(self) -> asyncio.Future[None] | None:
        """Smooth weighted round robin: with weights 5:3:1, any 9 turns go 5:3:1."""
        active = [p for p in PRIORITIES if self._waiting[p]]
        if not active:
            return None
        weights = {p: int(getattr(self._config.weights, p)) for p in active}
        for p in active:
            self._credit[p] += weights[p]
        chosen = max(active, key=lambda p: self._credit[p])
        self._credit[chosen] -= sum(weights.values())
        return self._waiting[chosen].popleft()

    def estimated_wait(self) -> float:
        """Little's law: wait = queue length / throughput, throughput = slots / hold time."""
        return min(60.0, (self.depth + 1) * self._avg_hold / self._slots)


class Slot:
    """A held gate slot that can be released any number of times but counts once."""

    def __init__(self, gate: Gate) -> None:
        self._gate: Gate | None = gate
        self._since = time.monotonic()

    def release(self) -> None:
        if self._gate is not None:
            gate, self._gate = self._gate, None
            gate.release(time.monotonic() - self._since)
