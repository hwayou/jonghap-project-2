"""동기 영상 재생용 시계."""

from threading import Lock

from dilemma_zone.application.ports.common.dto import TimePoint


class ReplayFrameClock:
    """동기 재생 중 마지막으로 디코딩한 프레임의 영상 시각을 제공한다."""

    def __init__(self, session_id: str) -> None:
        self._at = TimePoint(clock_id=f"video:{session_id}", ns=0)
        self._lock = Lock()

    def now(self) -> TimePoint:
        with self._lock:
            return self._at

    def advance_to(self, at: TimePoint) -> None:
        with self._lock:
            if at.clock_id != self._at.clock_id or at.ns < self._at.ns:
                raise ValueError(
                    "replay frame time must advance on the same video clock"
                )
            self._at = at
