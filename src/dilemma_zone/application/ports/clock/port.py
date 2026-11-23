"""앱의 현재 시각 조회 포트."""

from typing import Protocol

from dilemma_zone.application.ports.common.dto import TimePoint


class ClockPort(Protocol):
    """현재 시각을 시계 식별자와 나노초 값으로 반환한다.

    두 시각을 비교할 때는 clock_id가 같아야 한다.
    """

    def now(self) -> TimePoint: ...
