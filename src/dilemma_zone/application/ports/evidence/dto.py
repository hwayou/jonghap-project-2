"""처리 결과와 판정 근거 기록 데이터."""

from dataclasses import dataclass
from typing import Literal

from dilemma_zone.application.driving_state import DilemmaZoneDecision, DrivingState
from dilemma_zone.application.ports.common.dto import Issue, TimePoint


@dataclass(frozen=True, slots=True, kw_only=True)
class EvidenceRecord:
    operation: Literal["collect", "infer", "decide", "notify", "output"]
    recorded_at: TimePoint
    snapshot: DrivingState
    issues: tuple[Issue, ...] = ()
    decision: DilemmaZoneDecision | None = None
