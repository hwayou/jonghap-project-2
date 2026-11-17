"""앱의 현재 시각 조회 포트."""

from typing import Protocol

from dilemma_zone.application.ports.common.dto import TimePoint


class ClockPort(Protocol):
    """수집·판정·전달에 사용할 공통 현재 시각을 제공한다.

    UC-01A·01B·02·03·04가 호출한다. 실제 시계 또는 시험용 제어 시계가 구현하므로
    서비스가 시스템 시각에 직접 의존하지 않고 만료·반복 경계를 시험할 수 있다.
    관측의 공통 시각과 비교할 때는 TimePoint.clock_id가 일치해야 한다.
    """

    def now(self) -> TimePoint: ...
