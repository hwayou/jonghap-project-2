"""한 세션의 카메라 프레임과 IMU 표본을 모델 간에 공유하는 버퍼."""

from collections import deque
from dataclasses import dataclass
from threading import RLock

from dilemma_zone.application.ports.camera.dto import CameraFrame
from dilemma_zone.application.ports.common.dto import Issue, ObservationMeta, TimePoint
from dilemma_zone.application.ports.imu.dto import ImuSample
from dilemma_zone.application.ports.model_inference.dto import ModelInput


@dataclass(frozen=True, slots=True, kw_only=True)
class SensorInputs:
    frames: tuple[CameraFrame, ...] = ()
    imu_samples: tuple[ImuSample, ...] = ()


@dataclass(frozen=True, slots=True)
class BufferSnapshot:
    frame_sequences: tuple[int, ...]
    imu_count: int
    active_sequences: tuple[int, ...]
    released_through: tuple[tuple[str, int], ...]


class InferenceInputBuffer:
    """모델이 같은 프레임과 IMU 표본을 사용하도록 입력을 보관한다.

    1. append()로 한 세션의 프레임과 IMU 표본을 추가한다.
    2. acquire()로 모델에 전달할 입력을 하나 확보한다.
    3. 각 모델의 호출이 끝나면 성공 여부와 관계없이 complete()로 사용 종료를 알린다.

    버퍼는 모든 모델이 사용을 마쳤거나 폐기한 프레임을 순번대로 해제한다.
    """

    def __init__(
        self,
        *,
        session_id: str,
        clock_id: str,
        model_ids: tuple[str, ...],
        max_frames: int,
        max_imu_samples: int,
        max_in_flight: int,
        imu_window_ns: int,
        imu_enabled: bool = True,
    ) -> None:
        if not session_id.strip() or not clock_id.strip():
            raise ValueError("buffer requires a session and common clock")
        if not model_ids or any(not m.strip() for m in model_ids):
            raise ValueError("buffer requires model IDs")
        if len(set(model_ids)) != len(model_ids):
            raise ValueError("model IDs must be unique")
        for limit in (max_frames, max_imu_samples, max_in_flight):
            if type(limit) is not int or limit <= 0:
                raise ValueError("buffer limits must be positive integers")
        if max_in_flight > max_frames:
            raise ValueError("in-flight limit cannot exceed frame capacity")
        if type(imu_window_ns) is not int or imu_window_ns < 0:
            raise ValueError("IMU window must be nonnegative integer ns")
        self.session_id = session_id
        self.clock_id = clock_id
        self.model_ids = model_ids
        self.max_frames = max_frames
        self.max_imu_samples = max_imu_samples
        self.max_in_flight = max_in_flight
        self.imu_window_ns = imu_window_ns
        self._imu_enabled = imu_enabled
        self._lock = RLock()
        self._frames: dict[int, CameraFrame] = {}
        self._imu: deque[ImuSample] = deque()
        self._active: dict[int, set[str]] = {}
        self._started: set[int] = set()
        self._done: dict[str, set[int]] = {m: set() for m in model_ids}
        self._released = dict.fromkeys(model_ids, 0)
        self._next_sequence = 1
        self._last_frame: ObservationMeta | None = None
        self._last_imu: ObservationMeta | None = None

    def _at(self, meta: ObservationMeta) -> TimePoint:
        return meta.aligned_at or meta.source_at

    def _validate(self, meta: ObservationMeta, now: TimePoint) -> None:
        at = self._at(meta)
        if meta.session_id != self.session_id:
            raise ValueError("input belongs to another session")
        if any(t.clock_id != self.clock_id for t in (at, meta.received_at, now)):
            raise ValueError("input has no mapping to the buffer clock")
        if at.ns > meta.received_at.ns or meta.received_at.ns > now.ns:
            raise ValueError("input time is in the future")

    def _is_new(self, meta: ObservationMeta, previous: ObservationMeta | None) -> bool:
        if previous is None:
            return True
        if meta.record_id == previous.record_id:
            return False
        if self._at(meta).ns < self._at(previous).ns:
            raise ValueError("input arrived out of time order")
        return True

    def _trim_imu(self) -> None:
        if not self._imu or not self._frames:
            return
        earliest = min(self._at(f.meta).ns for f in self._frames.values())
        cutoff = earliest - self.imu_window_ns
        while self._imu and self._at(self._imu[0].meta).ns < cutoff:
            self._imu.popleft()

    def _finish_for_model(self, model_id: str, sequence: int) -> None:
        """앞선 순번이 모두 끝난 곳까지만 이 모델의 완료 순번을 높인다."""
        self._done[model_id].add(sequence)
        boundary = self._released[model_id]
        while boundary + 1 in self._done[model_id]:
            boundary += 1
            self._done[model_id].remove(boundary)
        self._released[model_id] = boundary

    def _release_frames(self) -> None:
        common = min(self._released.values())
        for sequence in tuple(self._frames):
            if sequence <= common:
                del self._frames[sequence]
                self._started.discard(sequence)
        self._trim_imu()

    def _discard_frames_without_imu(self, issues: list[Issue]) -> None:
        """IMU 시각이 프레임 시각을 지나면 대응 표본이 없는 미사용 프레임을 폐기한다."""
        if self._last_imu is None:
            return
        latest_ns = self._at(self._last_imu).ns
        for sequence, frame in self._frames.items():
            at = self._at(frame.meta).ns
            if sequence in self._started or latest_ns <= at:
                continue
            if any(
                at - self.imu_window_ns <= self._at(sample.meta).ns <= at
                for sample in self._imu
            ):
                continue
            self._started.add(sequence)
            for model_id in self.model_ids:
                self._finish_for_model(model_id, sequence)
            issues.append(
                Issue(
                    code="frame_discarded_no_imu",
                    detail=(
                        f"frame {frame.meta.record_id} (sequence {sequence}, at {at} ns) "
                        f"discarded: no IMU in its {self.imu_window_ns} ns lookback; "
                        f"accepted IMU stream has advanced to {latest_ns} ns"
                    ),
                )
            )
        self._release_frames()

    def append(self, inputs: SensorInputs, now: TimePoint) -> tuple[Issue, ...]:
        """센서 입력을 건별로 저장하고 거절·폐기 사유를 반환한다.

        1. 프레임의 세션과 시각을 확인한 뒤 남은 공간에 저장한다.
        2. 보관한 프레임에 필요한 IMU 표본을 남기고 새 표본을 추가한다.
           IMU 공간이 차면 새 표본을 거절한다. 보관 중인 프레임이 없으면
           가장 오래된 표본을 새 표본으로 교체한다.
        3. 대응하는 IMU 표본이 더는 도착할 수 없는 미사용 프레임을 폐기한다.

        프레임과 IMU 각각에서 직전에 받은 유효 입력과 ID가 같으면 건너뛴다.
        한 건을 거절해도 나머지 입력은 계속 처리한다.
        """
        issues: list[Issue] = []
        with self._lock:
            for frame in inputs.frames:
                try:
                    self._validate(frame.meta, now)
                    if not self._is_new(frame.meta, self._last_frame):
                        continue
                    if len(self._frames) >= self.max_frames:
                        raise BufferError("frame capacity reached; new frame rejected")
                    self._frames[self._next_sequence] = frame
                    self._next_sequence += 1
                    self._last_frame = frame.meta
                except (ValueError, BufferError) as exc:
                    issues.append(Issue(code="input_buffer_rejected", detail=str(exc)))
            if not self._imu_enabled:
                return tuple(issues)
            self._trim_imu()
            for sample in inputs.imu_samples:
                try:
                    self._validate(sample.meta, now)
                    if not self._is_new(sample.meta, self._last_imu):
                        continue
                    if len(self._imu) >= self.max_imu_samples:
                        if self._frames:
                            raise BufferError(
                                "IMU capacity reached; new sample rejected"
                            )
                        self._imu.popleft()
                    self._imu.append(sample)
                    self._last_imu = sample.meta
                except (ValueError, BufferError) as exc:
                    issues.append(Issue(code="input_buffer_rejected", detail=str(exc)))
            self._trim_imu()
            self._discard_frames_without_imu(issues)
        return tuple(issues)

    def latest_imu(self) -> ImuSample | None:
        with self._lock:
            return self._imu[-1] if self._imu else None

    def acquire(self) -> ModelInput | None:
        """아직 사용하지 않은 첫 프레임과 해당 촬영 구간의 IMU 표본을 반환한다.

        IMU 구간은 촬영 시각에서 imu_window_ns를 뺀 시점부터 촬영 시각까지이며
        양 끝을 포함한다. IMU를 사용하지 않으면 빈 표본 튜플을 전달한다.
        프레임이 없거나, IMU를 사용하는데 대응 표본이 없거나, 동시 처리 한도에
        도달하면 None을 반환한다.
        """
        with self._lock:
            if len(self._active) >= self.max_in_flight:
                return None
            for sequence, frame in self._frames.items():
                if sequence in self._started:
                    continue
                imu: tuple[ImuSample, ...] = ()
                if self._imu_enabled:
                    at = self._at(frame.meta).ns
                    imu = tuple(
                        s
                        for s in self._imu
                        if at - self.imu_window_ns <= self._at(s.meta).ns <= at
                    )
                    if not imu:
                        return None
                self._started.add(sequence)
                self._active[sequence] = set(self.model_ids)
                return ModelInput(sequence=sequence, frame=frame, imu_samples=imu)
            return None

    def complete(self, model_id: str, sequence: int) -> None:
        """지정한 모델이 해당 순번의 입력 사용을 마쳤다고 기록한다.

        등록되지 않은 모델, 사용 중이 아닌 순번, 중복 완료 요청은 ValueError로 알린다.
        """
        with self._lock:
            if model_id not in self._released:
                raise ValueError("unknown model ID")
            pending = self._active.get(sequence)
            if pending is None or model_id not in pending:
                raise ValueError("model input is not active or was already completed")
            pending.remove(model_id)
            self._finish_for_model(model_id, sequence)
            if not pending:
                del self._active[sequence]
            self._release_frames()

    def snapshot(self) -> BufferSnapshot:
        with self._lock:
            return BufferSnapshot(
                frame_sequences=tuple(self._frames),
                imu_count=len(self._imu),
                active_sequences=tuple(self._active),
                released_through=tuple(self._released.items()),
            )
