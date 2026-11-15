"""UC-01A: acquisition never waits for a model or changes perception state."""

from dilemma_zone.application.contracts import (
    CameraFrame,
    DrivingState,
    EvidenceRecord,
    ImuSample,
    Issue,
    Observation,
    SensorInputs,
    TimePoint,
)
from dilemma_zone.application.inference_input_buffer import InferenceInputBuffer
from dilemma_zone.application.ports.inbound import CollectHardwarePort
from dilemma_zone.application.ports.outbound import (
    ClockPort,
    EvidencePort,
    ReadCameraFramesPort,
    ReadImuSamplesPort,
    ReadSpeedObservationPort,
)
from dilemma_zone.application.state import DrivingStateStore, record_evidence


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
    """

    def __init__(
        self,
        *,
        state_store: DrivingStateStore,
        inference_input_buffer: InferenceInputBuffer,
        app_clock: ClockPort,
        camera_reader: ReadCameraFramesPort,
        imu_reader: ReadImuSamplesPort,
        vehicle_speed_reader: ReadSpeedObservationPort,
        evidence_recorder: EvidencePort,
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

    def collect(self) -> DrivingState:
        """센서 입력을 수집하고 버퍼·주행상태·처리 기록에 반영한다."""
        with self.state_store.collection_lock:
            previous = self.state_store.snapshot().hardware
            issues: list[Issue] = []

            inputs = self._read_sensor_inputs(issues)
            speed = self._read_speed(previous.speed, issues)
            now = self.app_clock.now()

            issues.extend(self.inference_input_buffer.append(inputs, now))
            state = self.state_store.publish_hardware(
                speed, self.inference_input_buffer.latest_imu(), now, tuple(issues)
            )
            self._record_collection(state, now, tuple(issues))
            return self.state_store.snapshot()

    def _read_sensor_inputs(self, issues: list[Issue]) -> SensorInputs:
        return SensorInputs(
            frames=self._read_camera_frames(issues),
            imu_samples=self._read_imu_samples(issues),
        )

    def _read_camera_frames(self, issues: list[Issue]) -> tuple[CameraFrame, ...]:
        try:
            frames = self.camera_reader.read_frames()
            if not isinstance(frames, tuple) or any(
                not isinstance(frame, CameraFrame) for frame in frames
            ):
                raise ValueError("camera provider returned invalid frames")
            return frames
        except Exception as exc:
            issues.append(Issue(code="collection_failed", detail=f"camera: {exc}"))
            return ()

    def _read_imu_samples(self, issues: list[Issue]) -> tuple[ImuSample, ...]:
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
