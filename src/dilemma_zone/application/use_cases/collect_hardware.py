"""UC-01A: acquisition never waits for a model or changes perception state."""

from collections.abc import Callable, Iterator
from threading import RLock

from dilemma_zone.application.driving_state import DrivingState, HardwareState
from dilemma_zone.application.inference_input_buffer import (
    InferenceInputBuffer,
    SensorInputs,
)
from dilemma_zone.application.ports.camera.dto import CameraFrame
from dilemma_zone.application.ports.camera.port import ReadCameraFramesPort
from dilemma_zone.application.ports.clock.port import ClockPort
from dilemma_zone.application.ports.common.dto import Issue, Observation, TimePoint
from dilemma_zone.application.ports.evidence.dto import EvidenceRecord
from dilemma_zone.application.ports.evidence.port import EvidencePort
from dilemma_zone.application.ports.inbound import CollectHardwarePort
from dilemma_zone.application.ports.speed.port import ReadSpeedObservationPort
from dilemma_zone.application.state_store import DrivingStateStore, record_evidence


class CollectHardwareService(CollectHardwarePort):
    """추론에 필요한 데이터를 수집하여 저장한다.

    Attributes:

        [데이터 보관]
        state_store:            주행상태 및 판정결과 저장소
        inference_input_buffer: 추론에 필요한 데이터 전용 버퍼

        [데이터 조회]
        app_clock:              앱의 현재 시각
        camera_reader:          RGB·depth 프레임 리더
        vehicle_speed_reader:   자차 현재 속도 리더

        [처리 기록]
        evidence_recorder:      결과 및 실패 로그 기록기

        [동시성 제어]
        _collection_lock:       수집 작업 중복 실행 방지
    """

    def __init__(
        self,
        *,
        state_store: DrivingStateStore,
        inference_input_buffer: InferenceInputBuffer,
        app_clock: ClockPort,
        camera_reader: ReadCameraFramesPort,
        vehicle_speed_reader: ReadSpeedObservationPort,
        evidence_recorder: EvidencePort,
        on_camera_frame: Callable[[CameraFrame], None] | None = None,
    ) -> None:
        if state_store.snapshot().session_id != inference_input_buffer.session_id:
            raise ValueError("state and input buffer must use the same session")
        self.state_store = state_store
        self.inference_input_buffer = inference_input_buffer
        self.app_clock = app_clock
        self.camera_reader = camera_reader
        self.vehicle_speed_reader = vehicle_speed_reader
        self.evidence_recorder = evidence_recorder
        self.on_camera_frame = on_camera_frame
        self.record_frame = getattr(evidence_recorder, "capture", None)
        self._collection_lock = RLock()

    def collect(self, frames: tuple[CameraFrame, ...] | None = None) -> DrivingState:
        """프레임과 속도를 수집하고 버퍼·주행상태·처리 기록에 반영한다."""
        with self._collection_lock:
            issues: list[Issue] = []

            if frames is None:
                captured = []
                try:
                    for snapshot in self.capture():
                        assert snapshot.latest_frame is not None
                        captured.append(snapshot.latest_frame)
                except Exception as exc:
                    issues.append(
                        Issue(code="collection_failed", detail=f"camera: {exc}")
                    )
                frames = tuple(captured)
            speed = self._read_speed(issues)
            collected_at = self.app_clock.now()

            issues.extend(
                self.inference_input_buffer.append(SensorInputs(frames=frames), collected_at)
            )

            collection_issues = tuple(issues)
            hardware = HardwareState(issues=collection_issues)
            state = self.state_store.publish_speed(speed, hardware=hardware)

            self._record_collection(state, collected_at, collection_issues)

            return self.state_store.snapshot()

    def refresh_speed(self) -> bool:
        """Consume an available observation without repeating capture or perception."""
        with self._collection_lock:
            issues: list[Issue] = []
            previous = self.state_store.snapshot().speed
            current = self._read_speed(issues)
            if current is previous:
                return False
            state = self.state_store.publish_speed(current)
            self._record_collection(state, self.app_clock.now(), tuple(issues))
            return True

    def capture(self, limit: int | None = None) -> Iterator[DrivingState]:
        """카메라를 한 번 읽는다. 반환된 프레임을 순회할 때마다 새 스냅샷을 게시한다."""
        frames = self.camera_reader.read_frames()
        if not isinstance(frames, tuple) or any(
            not isinstance(f, CameraFrame) for f in frames
        ):
            raise ValueError("camera provider returned invalid frames")
        return (self._publish_frame(frame) for frame in frames[:limit])

    def _publish_frame(self, frame: CameraFrame) -> DrivingState:
        if self.record_frame is not None:
            self.record_frame(frame)
        if self.on_camera_frame is not None:
            self.on_camera_frame(frame)
            self.refresh_speed()
        return self.state_store.publish_frame(frame)

    def _read_speed(self, issues: list[Issue]) -> Observation[float] | None:
        previous = self.state_store.snapshot().speed
        try:
            current = self.vehicle_speed_reader.read_speed()
            if current is None:
                return previous
            if not isinstance(current, Observation):
                raise ValueError("speed provider returned an invalid observation")
            if current.meta.session_id != self.inference_input_buffer.session_id:
                issues.append(Issue(code="session_mismatch", detail="speed"))
                return None
            if previous is not None:
                old = previous.meta.aligned_at or previous.meta.source_at
                new = current.meta.aligned_at or current.meta.source_at
                if old.clock_id == new.clock_id and new.ns < old.ns:
                    issues.append(Issue(code="out_of_order", detail="speed"))
                    return previous
            return current
        except Exception as exc:
            issues.append(Issue(code="collection_failed", detail=f"speed: {exc}"))
            return None

    def _record_collection(
        self, state: DrivingState, at: TimePoint, issues: tuple[Issue, ...]
    ) -> None:
        """반영한 상태와 수집·저장 실패 사유를 기록한다."""
        record_evidence(
            self.state_store,
            self.evidence_recorder,
            EvidenceRecord(
                operation="collect",
                recorded_at=at,
                snapshot=state,
                issues=issues,
            ),
        )
