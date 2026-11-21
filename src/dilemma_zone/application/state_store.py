"""주행상태와 처리 결과를 버전별로 갱신하는 저장소."""

from dataclasses import replace
from threading import Condition, Event, RLock

from dilemma_zone.application.ports.camera.dto import CameraFrame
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
)


class DrivingStateStore:
    """같은 세션의 관측·판정·전달 결과를 갱신하고 불변 스냅샷을 제공한다.

    상태 잠금은 조회·갱신 중에만 유지한다. 외부 포트를 호출할 때는 상태 잠금을
    풀어 다른 작업이 최신 상태를 읽거나 갱신할 수 있게 한다.
    """

    def __init__(self, session_id: str) -> None:
        if not session_id.strip():
            raise ValueError("a session ID is required")
        self._state = DrivingState(session_id=session_id)
        self._lock = RLock()
        self._frame_changed = Condition(self._lock)
        self.inference_lock = RLock()
        self.decision_lock = RLock()
        self.notification_lock = RLock()
        self.output_lock = RLock()

    def snapshot(self) -> DrivingState:
        with self._lock:
            return self._state

    def publish_frame(self, frame: CameraFrame) -> DrivingState:
        """원본 객체를 참조하는 새 스냅샷을 게시한다. 판정용 관측 버전은 유지한다."""
        with self._frame_changed:
            state = self._state
            if frame.meta.session_id != state.session_id:
                raise ValueError("camera frame belongs to another session")
            self._state = replace(
                state,
                latest_frame=frame,
                frame_sequence=state.frame_sequence + 1,
                version=state.version + 1,
            )
            self._frame_changed.notify_all()
            return self._state

    def wait_for_frame(self, after: int, finished: Event) -> DrivingState | None:
        with self._frame_changed:
            self._frame_changed.wait_for(
                lambda: self._state.frame_sequence > after or finished.is_set()
            )
            return self._state if self._state.frame_sequence > after else None

    def finish_capture(self, finished: Event) -> None:
        """이번 실행의 대기를 종료한다. 아직 읽지 않은 마지막 프레임은 조회할 수 있다."""
        with self._frame_changed:
            finished.set()
            self._frame_changed.notify_all()

    def _publish(self, state: DrivingState) -> DrivingState:
        """상태 버전을 높이고, 판정용 관측·추론 입력 순번·추론 사유가 바뀌면 관측 버전도 높인다."""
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
        """더 큰 입력 순번의 추론 결과만 저장한다. 저장하면 True, 같은 순번이나 이전 순번이면 False를 반환한다."""
        with self._lock:
            s = self._state
            if input_sequence <= s.perception.input_sequence:
                return False
            self._publish(
                replace(
                    s,
                    perception=replace(
                        s.perception,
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

    def publish_estimated_speed(
        self, speed: Observation[float], at: TimePoint
    ) -> DrivingState:
        with self._lock:
            state = self._state
            perception = replace(
                state.perception,
                estimated_speed=speed,
                version=state.perception.version + 1,
                updated_at=at,
            )
            return self._publish(replace(state, perception=perception))

    def publish_decision(self, decision: DilemmaZoneDecision) -> bool:
        """판정을 저장하면 True를 반환한다.

        판정에 사용한 관측 버전이 현재 버전과 다르거나 같은 시계에서 판정 시각이
        기존 판정보다 이르면 기존 상태를 유지하고 False를 반환한다.
        """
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
    """처리 근거를 기록한다. 실패하면 recording_issue에 사유를 남기고 다음 기록에 성공하면 지운다."""
    try:
        port.record(record)
    except Exception as exc:
        store.record_issue(
            Issue(code="recording_failed", detail=str(exc) or type(exc).__name__)
        )
    else:
        store.record_issue(None)
