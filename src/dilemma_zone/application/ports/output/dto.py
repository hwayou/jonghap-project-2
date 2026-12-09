"""주행상태 출력 데이터."""

from dataclasses import dataclass

from dilemma_zone.application.driving_state import DilemmaZoneDecision, DrivingState
from dilemma_zone.application.ports.common.dto import TimePoint


@dataclass(frozen=True, slots=True, kw_only=True)
class OutputRequest:
    """출력할 주행상태와 요청 시각에 유효한 판정을 함께 전달한다.

    snapshot.decision에는 마지막으로 저장한 판정이 남아 있을 수 있다.
    화면에 표시할 현재 판정은 current_decision에서 읽으며, 유효한 판정이 없으면 None이다.
    """

    requested_at: TimePoint
    snapshot: DrivingState
    current_decision: DilemmaZoneDecision | None
