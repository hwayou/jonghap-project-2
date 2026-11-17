"""주행상태 출력 데이터."""

from dataclasses import dataclass

from dilemma_zone.application.driving_state import DilemmaZoneDecision, DrivingState
from dilemma_zone.application.ports.common.dto import TimePoint


@dataclass(frozen=True, slots=True, kw_only=True)
class OutputRequest:
    requested_at: TimePoint
    snapshot: DrivingState
    current_decision: DilemmaZoneDecision | None
