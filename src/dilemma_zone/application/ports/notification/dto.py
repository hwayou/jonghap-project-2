"""경고·해제·판단불가 알림 전달 데이터."""

from dataclasses import dataclass

from dilemma_zone.application.driving_state import DilemmaZoneDecision
from dilemma_zone.application.ports.common.dto import DrivingContext, Issue, TimePoint
from dilemma_zone.domain.values import Judgement, NotificationIntent


@dataclass(frozen=True, slots=True, kw_only=True)
class NotificationRequest:
    delivery_key: str
    semantic_key: str
    requested_at: TimePoint
    state_version: int
    decision_version: int
    context: DrivingContext | None
    judgement: Judgement
    intent: NotificationIntent
    issues: tuple[Issue, ...]
    decision: DilemmaZoneDecision | None
