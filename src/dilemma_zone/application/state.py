"""공유 주행상태의 보관·버전 관리와 처리 결과 반영."""

from dataclasses import replace
from threading import RLock

from .contracts import (
    Assessment,
    DeliveryReceipt,
    DrivingObservations,
    DrivingState,
    EvidenceRecord,
    Issue,
    TimePoint,
)
from .ports.outbound import EvidencePort


class DrivingStateStore:
    """불변 스냅샷을 게시한다. 외부 포트 호출 중에는 상태 잠금을 잡지 않는다."""

    def __init__(self, session_id: str) -> None:
        if not session_id.strip():
            raise ValueError("a session ID is required")
        self._state = DrivingState(session_id=session_id)
        self._lock = RLock()
        self.collection_lock = RLock()
        self.evaluation_lock = RLock()
        self.notification_lock = RLock()
        self.output_lock = RLock()

    def snapshot(self) -> DrivingState:
        with self._lock:
            return self._state

    def publish_observations(
        self,
        observations: DrivingObservations,
        at: TimePoint,
        issues: tuple[Issue, ...],
    ) -> DrivingState:
        with self._lock:
            s = self._state
            changed = observations != s.observations
            self._state = replace(
                s,
                version=s.version + 1,
                observation_version=s.observation_version + int(changed),
                observations=observations,
                collected_at=at,
                collection_issues=issues,
            )
            return self._state

    def publish_assessment(self, assessment: Assessment) -> bool:
        with self._lock:
            s = self._state
            if assessment.observation_version != s.observation_version:
                return False
            old = s.assessment
            if (
                old is not None
                and old.evaluated_at.clock_id == assessment.evaluated_at.clock_id
                and old.evaluated_at.ns > assessment.evaluated_at.ns
            ):
                return False
            self._state = replace(
                s,
                version=s.version + 1,
                assessment_version=s.assessment_version + 1,
                assessment=assessment,
            )
            return True

    def record_delivery(self, receipt: DeliveryReceipt, *, notification: bool) -> None:
        with self._lock:
            self._state = replace(
                self._state,
                version=self._state.version + 1,
                notification_delivery=receipt
                if notification
                else self._state.notification_delivery,
                output_delivery=self._state.output_delivery
                if notification
                else receipt,
            )

    def record_issue(self, issue: Issue | None) -> None:
        with self._lock:
            if self._state.recording_issue != issue:
                self._state = replace(
                    self._state,
                    version=self._state.version + 1,
                    recording_issue=issue,
                )


def record_evidence(
    store: DrivingStateStore, port: EvidencePort, record: EvidenceRecord
) -> None:
    try:
        port.record(record)
    except Exception as exc:
        store.record_issue(
            Issue(code="recording_failed", detail=str(exc) or type(exc).__name__)
        )
    else:
        store.record_issue(None)
