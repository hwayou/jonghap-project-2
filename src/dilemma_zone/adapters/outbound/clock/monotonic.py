"""보드와 실시간 입력 어댑터가 공유하는 호스트 단조 시계."""

from time import monotonic_ns

from dilemma_zone.adapter_plugins import AdapterContext
from dilemma_zone.application.ports.common.dto import TimePoint


class MonotonicClock:
    def __init__(self, clock_id: str) -> None:
        self.clock_id = clock_id

    def now(self) -> TimePoint:
        return TimePoint(clock_id=self.clock_id, ns=monotonic_ns())


def build(context: AdapterContext) -> MonotonicClock:
    return MonotonicClock(context.clock.now().clock_id)
