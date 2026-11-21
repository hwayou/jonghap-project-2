"""UC-01A: acquisition never waits for a model or changes perception state."""

from collections.abc import Callable, Iterator
from threading import RLock

from dilemma_zone.application.driving_state import DrivingState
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
from dilemma_zone.application.ports.imu.dto import ImuSample
from dilemma_zone.application.ports.imu.port import ReadImuSamplesPort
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
        imu_reader:             IMU 리더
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
        imu_reader: ReadImuSamplesPort | None,
        vehicle_speed_reader: ReadSpeedObservationPort | None,
        evidence_recorder: EvidencePort,
        on_camera_frame: Callable[[CameraFrame], None] | None = None,
    ) -> None:
        if state_store.snapshot().session_id != inference_input_buffer.session_id:
            raise ValueError("state and input buffer must use the same session")
        self.state_store = state_store
        self.inference_input_buffer = inference_input_buffer
        self.app_clock = app_clock
        self.camera_reader = camera_reader
        self.imu_reader = imu_reader
        self.vehicle_speed_reader = vehicle_speed_reader
        self.evidence_recorder = evidence_recorder
        self.on_camera_frame = on_camera_frame
        self._collection_lock = RLock()

    def collect(self, frames: tuple[CameraFrame, ...] | None = None) -> DrivingState:
        """데이터를 수집하고 버퍼·주행상태·처리 기록에 반영한다.

        1. RGB·depth 프레임 수집
        2. IMU 수집
        3. 속도 수집
        4. 추론 입력 버퍼 저장
        5. 주행상태 갱신
        6. 수집 결과 로그 저장
        """
        with self._collection_lock:
            previous_speed = self.state_store.snapshot().hardware.speed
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
            imu_samples = self._read_imu_samples(issues)
            speed = self._read_speed(previous_speed, issues)
            collected_at = self.app_clock.now()

            issues.extend(
                self._store_inference_inputs(frames, imu_samples, collected_at)
            )

            collection_issues = tuple(issues)
            state = self._update_hardware_state(speed, collected_at, collection_issues)

            self._record_collection(state, collected_at, collection_issues)

            return self.state_store.snapshot()

    def capture(self, limit: int | None = None) -> Iterator[DrivingState]:
        """카메라를 한 번 읽는다. 반환된 프레임을 순회할 때마다 새 스냅샷을 게시한다."""
        frames = self.camera_reader.read_frames()
        if not isinstance(frames, tuple) or any(
            not isinstance(f, CameraFrame) for f in frames
        ):
            raise ValueError("camera provider returned invalid frames")
        return (self._publish_frame(frame) for frame in frames[:limit])

    def _publish_frame(self, frame: CameraFrame) -> DrivingState:
        if self.on_camera_frame is not None:
            self.on_camera_frame(frame)
        return self.state_store.publish_frame(frame)

    def _read_imu_samples(self, issues: list[Issue]) -> tuple[ImuSample, ...]:
        if self.imu_reader is None:
            return ()
        try:
            imu_samples = self.imu_reader.read_samples()
            if not isinstance(imu_samples, tuple) or any(
                not isinstance(sample, ImuSample) for sample in imu_samples
            ):
                raise ValueError("IMU provider returned invalid samples")
            return imu_samples
        except Exception as exc:
            issues.append(Issue(code="collection_failed", detail=f"imu: {exc}"))
            return ()

    def _read_speed(
        self, previous: Observation[float] | None, issues: list[Issue]
    ) -> Observation[float] | None:
        try:
            if self.vehicle_speed_reader is None:
                return None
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

    def _store_inference_inputs(
        self,
        frames: tuple[CameraFrame, ...],
        imu_samples: tuple[ImuSample, ...],
        collected_at: TimePoint,
    ) -> tuple[Issue, ...]:
        """RGB·depth 묶음과 IMU를 보관하고 버퍼의 거절 사유를 반환한다."""
        return self.inference_input_buffer.append(
            SensorInputs(frames=frames, imu_samples=imu_samples), collected_at
        )

    def _update_hardware_state(
        self,
        speed: Observation[float] | None,
        collected_at: TimePoint,
        issues: tuple[Issue, ...],
    ) -> DrivingState:
        """수집한 속도와 버퍼에 수용된 최신 IMU, 전체 실패 사유를 상태에 반영한다."""
        return self.state_store.publish_hardware(
            speed, self.inference_input_buffer.latest_imu(), collected_at, issues
        )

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
