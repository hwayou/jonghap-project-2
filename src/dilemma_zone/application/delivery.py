from hashlib import sha256
from uuid import uuid4

from dilemma_zone.domain.values import Judgement, NotificationIntent

from .models import (
    DeliveryPolicy,
    DeliveryReceipt,
    EvidenceRecord,
    Issue,
    NotificationRequest,
    OutputRequest,
)
from .ports import ClockPort, EvidencePort, NotificationPort, OutputPort
from .viewmodel import ViewModelStore, record_evidence


class DeliverNotificationService:
    """UC-03. 폴링·큐 소비자가 같은 진입점을 호출한다."""

    def __init__(
        self,
        *,
        store: ViewModelStore,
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
            assessment = state.current_assessment(now)
            issues: tuple[Issue, ...]
            if assessment is None:
                judgement = Judgement.UNDETERMINED
                intent = NotificationIntent.UNDETERMINED
                issues = (
                    Issue(
                        code="assessment_pending_or_expired",
                        detail="no current assessment for this observation version and time",
                    ),
                )
                if state.assessment is not None:
                    issues += state.assessment.issues
            else:
                judgement = assessment.judgement
                intent = assessment.notification
                issues = assessment.issues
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
                viewmodel_version=state.version,
                assessment_version=state.assessment_version,
                context=state.observations.context,
                judgement=judgement,
                intent=intent,
                issues=issues,
                assessment=assessment,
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
                viewmodel_version=state.version,
                assessment_version=state.assessment_version,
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


class OutputDrivingStateService:
    """UC-04. 관측·판정 버전을 포함한 한 스냅샷을 출력한다."""

    def __init__(
        self,
        *,
        store: ViewModelStore,
        clock: ClockPort,
        output: OutputPort,
        evidence: EvidencePort,
    ) -> None:
        self.store = store
        self.clock = clock
        self.output_port = output
        self.evidence = evidence

    def output(self) -> DeliveryReceipt:
        with self.store.output_lock:
            state = self.store.snapshot()
            now = self.clock.now()
            request = OutputRequest(
                requested_at=now,
                snapshot=state,
                current_assessment=state.current_assessment(now),
            )
            failure: tuple[Issue, ...] = ()
            try:
                self.output_port.output(request)
            except Exception as exc:
                failure = (
                    Issue(code="output_failed", detail=str(exc) or type(exc).__name__),
                )
            receipt = DeliveryReceipt(
                delivery_key=uuid4().hex,
                semantic_key=str(state.version),
                viewmodel_version=state.version,
                assessment_version=state.assessment_version,
                processed_at=self.clock.now(),
                success=not failure,
                issues=failure,
            )
            self.store.record_delivery(receipt, notification=False)
            record_evidence(
                self.store,
                self.evidence,
                EvidenceRecord(
                    operation="output",
                    recorded_at=receipt.processed_at,
                    snapshot=self.store.snapshot(),
                    issues=failure,
                ),
            )
            return receipt
