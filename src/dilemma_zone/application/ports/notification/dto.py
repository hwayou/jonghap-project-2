"""경고·해제·판단불가 알림 전달 데이터."""

from dataclasses import dataclass

from dilemma_zone.application.driving_state import DilemmaZoneDecision
from dilemma_zone.application.ports.common.dto import DrivingContext, Issue, TimePoint
from dilemma_zone.domain.values import Judgement, NotificationIntent


@dataclass(frozen=True, slots=True, kw_only=True)
class NotificationRequest:
    """운전자에게 전달할 알림 상태(intent)와 그 근거를 담는다.

    semantic_key는 같은 내용의 알림을 식별한다. 직전 전달에 실패해 같은
    알림을 재시도할 때는 delivery_key를 그대로 쓴다.
    유효한 판정이 없으면 decision은 None이며 판단불가 알림을 요청한다.
    """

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
