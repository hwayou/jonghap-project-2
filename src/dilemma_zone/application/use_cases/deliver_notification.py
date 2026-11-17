from hashlib import sha256
from uuid import uuid4

from dilemma_zone.application.policies import DeliveryPolicy
from dilemma_zone.application.ports.clock.port import ClockPort
from dilemma_zone.application.ports.common.dto import DeliveryReceipt, Issue
from dilemma_zone.application.ports.evidence.dto import EvidenceRecord
from dilemma_zone.application.ports.evidence.port import EvidencePort
from dilemma_zone.application.ports.inbound import DeliverNotificationPort
from dilemma_zone.application.ports.notification.dto import NotificationRequest
from dilemma_zone.application.ports.notification.port import NotificationPort
from dilemma_zone.application.state_store import DrivingStateStore, record_evidence
from dilemma_zone.domain.values import Judgement, NotificationIntent


class DeliverNotificationService(DeliverNotificationPort):
    """주행상태에 맞는 알림을 전달하고 전달 결과를 기록한다.

    폴링·큐 소비자가 같은 진입점을 호출한다.

    Attributes:

        [데이터 보관]
        store:        주행상태 및 판정결과 저장소

        [데이터 조회]
        clock:        앱의 현재 시각

        [알림 전달]
        notification: 경고·해제·판단불가 알림 전달기

        [정책·설정]
        policy:       성공한 알림의 반복 전달 정책

        [처리 기록]
        evidence:     결과 및 실패 로그 기록기
    """

    def __init__(
        self,
        *,
        store: DrivingStateStore,
        clock: ClockPort,
        notification: NotificationPort,
        policy: DeliveryPolicy,
        evidence: EvidencePort,
    ) -> None:
        self.store = store
        self.clock = clock
        self.notification = notification
        self.policy = policy
        self.evidence = evidence

    def deliver(self) -> DeliveryReceipt | None:
        with self.store.notification_lock:
            state = self.store.snapshot()
            now = self.clock.now()
            decision = state.current_decision(now)
            issues: tuple[Issue, ...]
            if decision is None:
                judgement = Judgement.UNDETERMINED
                intent = NotificationIntent.UNDETERMINED
                issues = (
                    Issue(
                        code="decision_pending_or_expired",
                        detail="no current decision for this observation version and time",
                    ),
                )
                if state.decision is not None:
                    issues += state.decision.issues
            else:
                judgement = decision.judgement
                intent = decision.notification
                issues = decision.issues
            signal = state.observations.signal
            event_id = (
                signal.value.yellow_event_id
                if signal is not None and signal.value is not None
                else None
            )
            semantic_key = sha256(
                repr(
                    (
                        state.session_id,
                        state.observations.context,
                        event_id,
                        judgement,
                        intent,
                        issues,
                    )
                ).encode()
            ).hexdigest()
            previous = state.notification_delivery
            if (
                previous is not None
                and previous.semantic_key == semantic_key
                and previous.success
            ):
                interval = self.policy.repeat_interval_ns
                if interval is None or (
                    previous.processed_at.clock_id == now.clock_id
                    and 0 <= now.ns - previous.processed_at.ns < interval
                ):
                    return None
            delivery_key = (
                previous.delivery_key
                if previous is not None
                and previous.semantic_key == semantic_key
                and not previous.success
                else uuid4().hex
            )
            request = NotificationRequest(
                delivery_key=delivery_key,
                semantic_key=semantic_key,
                requested_at=now,
                state_version=state.version,
                decision_version=state.decision_version,
                context=state.observations.context,
                judgement=judgement,
                intent=intent,
                issues=issues,
                decision=decision,
            )
            failure: tuple[Issue, ...] = ()
            try:
                self.notification.notify(request)
            except Exception as exc:
                failure = (
                    Issue(
                        code="notification_failed",
                        detail=str(exc) or type(exc).__name__,
                    ),
                )
            receipt = DeliveryReceipt(
                delivery_key=delivery_key,
                semantic_key=semantic_key,
                state_version=state.version,
                decision_version=state.decision_version,
                processed_at=self.clock.now(),
                success=not failure,
                issues=failure,
            )
            self.store.record_delivery(receipt, notification=True)
            record_evidence(
                self.store,
                self.evidence,
                EvidenceRecord(
                    operation="notify",
                    recorded_at=receipt.processed_at,
                    snapshot=self.store.snapshot(),
                    issues=failure,
                ),
            )
            return receipt
