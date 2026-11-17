"""공유 주행상태의 보관·버전 관리와 처리 결과 반영."""

from dataclasses import replace
from threading import RLock

from dilemma_zone.application.ports.common.dto import (
    DeliveryReceipt,
    Issue,
    Observation,
    TimePoint,
)
from dilemma_zone.application.ports.evidence.dto import EvidenceRecord
from dilemma_zone.application.ports.evidence.port import EvidencePort
from dilemma_zone.application.ports.imu.dto import ImuSample
from dilemma_zone.application.ports.model_inference.dto import (
    ModelResult,
    PerceptionObservations,
)

from .driving_state import (
    DilemmaZoneDecision,
    DrivingState,
    HardwareState,
    PerceptionState,
)


class DrivingStateStore:
    """주행상태와 처리 결과를 갱신하고 불변 스냅샷을 제공한다.

    외부 포트 호출 중에는 상태 잠금을 잡지 않는다.

    Attributes:

        [데이터 보관]
        _state:            현재 주행상태 스냅샷

        [동시 접근 제어]
        _lock:             상태 조회·갱신 잠금
        inference_lock:    추론 작업 간 중복 실행 방지 잠금
        decision_lock:     판정 작업 간 중복 실행 방지 잠금
        notification_lock: 알림 작업 간 중복 실행 방지 잠금
        output_lock:       출력 작업 간 중복 실행 방지 잠금
    """

    def __init__(self, session_id: str) -> None:
        if not session_id.strip():
            raise ValueError("a session ID is required")
        self._state = DrivingState(session_id=session_id)
        self._lock = RLock()
        self.inference_lock = RLock()
        self.decision_lock = RLock()
        self.notification_lock = RLock()
        self.output_lock = RLock()

    def snapshot(self) -> DrivingState:
        with self._lock:
            return self._state

    def _publish(self, state: DrivingState) -> DrivingState:
        previous = self._state
        changed = (
            state.observations != previous.observations
            or state.perception.input_sequence != previous.perception.input_sequence
            or state.perception.issues != previous.perception.issues
        )
        self._state = replace(
            state,
            version=previous.version + 1,
            observation_version=previous.observation_version + int(changed),
        )
        return self._state

    def publish_hardware(
        self,
        speed: Observation[float] | None,
        latest_imu: ImuSample | None,
        at: TimePoint,
        issues: tuple[Issue, ...],
    ) -> DrivingState:
        with self._lock:
            s = self._state
            changed = (speed, latest_imu, issues) != (
                s.hardware.speed,
                s.hardware.latest_imu,
                s.hardware.issues,
            )
            return self._publish(
                replace(
                    s,
                    hardware=HardwareState(
                        speed=speed,
                        latest_imu=latest_imu,
                        version=s.hardware.version + int(changed),
                        updated_at=at,
                        issues=issues,
                    ),
                )
            )

    def publish_perception(
        self,
        observations: PerceptionObservations,
        results: tuple[ModelResult, ...],
        input_sequence: int,
        at: TimePoint,
        issues: tuple[Issue, ...],
    ) -> bool:
        with self._lock:
            s = self._state
            if input_sequence <= s.perception.input_sequence:
                return False
            self._publish(
                replace(
                    s,
                    perception=PerceptionState(
                        observations=observations,
                        results=results,
                        input_sequence=input_sequence,
                        version=s.perception.version + 1,
                        updated_at=at,
                        issues=issues,
                    ),
                )
            )
            return True

    def publish_decision(self, decision: DilemmaZoneDecision) -> bool:
        with self._lock:
            s = self._state
            if decision.observation_version != s.observation_version:
                return False
            old = s.decision
            if (
                old is not None
                and old.decided_at.clock_id == decision.decided_at.clock_id
                and old.decided_at.ns > decision.decided_at.ns
            ):
                return False
            self._state = replace(
                s,
                version=s.version + 1,
                decision_version=s.decision_version + 1,
                decision=decision,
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
