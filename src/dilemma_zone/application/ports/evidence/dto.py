"""처리 결과와 판정 근거 기록 데이터."""

from dataclasses import dataclass
from typing import Literal

from dilemma_zone.application.driving_state import DilemmaZoneDecision, DrivingState
from dilemma_zone.application.ports.common.dto import Issue, TimePoint


@dataclass(frozen=True, slots=True, kw_only=True)
class EvidenceRecord:
    """한 작업의 종류, 시각, 당시의 주행상태와 문제 사유를 기록한다.

    판정 작업에서는 decision에 그때 계산한 판정을 담는다. 새 관측이 들어와
    그 판정을 저장하지 못한 경우에는 snapshot.decision과 다를 수 있다.
    """

    operation: Literal[
        "collect", "infer", "estimate_speed", "decide", "notify", "output"
    ]
    recorded_at: TimePoint
    snapshot: DrivingState
    issues: tuple[Issue, ...] = ()
    decision: DilemmaZoneDecision | None = None
