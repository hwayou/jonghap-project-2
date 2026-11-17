"""Bounded shared inputs with one completion boundary per model."""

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
    """RGB·depth 묶음과 IMU를 보관하고 추론 입력 구성 및 사용 완료를 관리한다.

    용량 한도에 도달하면 새 입력을 거절하며, 모델이 사용 중인 프레임은 유지한다.
    용량과 IMU 조회 구간은 생성 시 주입하며, 내장 실차 기준값은 없다.
    모델은 입력 사용을 마친 뒤 complete()로 완료를 알려야 한다.
    IMU 스트림이 이미 프레임 시각을 지났고 대응 표본이 없는 미사용 프레임은
    더 이상 복구할 수 없으므로 폐기 사유와 함께 모든 모델의 해제 경계에 반영한다.

    Attributes:

        [입력 식별]
        session_id:      입력이 속한 세션 ID
        clock_id:        입력 시각 비교에 사용하는 공통 시계 ID
        model_ids:       입력을 공유하는 모델 ID 목록

        [버퍼 설정]
        max_frames:      영상 프레임 보관 한도
        max_imu_samples: IMU 표본 보관 한도
        max_in_flight:   동시 처리 입력 수 한도
        imu_window_ns:   프레임 시각 이전 IMU 조회 구간(ns)

        [데이터 보관]
        _frames:         입력 순번별 RGB·depth 프레임 묶음
        _imu:            시간순 IMU 표본

        [처리 추적]
        _active:         처리 중인 입력별 사용 미완료 모델 ID 집합
        _started:        추론을 시작했거나 폐기로 처리한 입력 순번 집합
        _done:           모델별 완료 경계 이후의 사용 종료·폐기된 입력 순번 집합
        _released:       모델별 연속 사용 완료 경계
        _next_sequence:  다음 프레임에 부여할 입력 순번

        [중복·순서 검사]
        _last_frame:     마지막으로 수용한 프레임의 메타데이터
        _last_imu:       마지막으로 수용한 IMU 표본의 메타데이터

        [동시 접근 제어]
        _lock:           입력 보관·확보·완료 처리 잠금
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
        if not self._frames:
            return
        earliest = min(self._at(f.meta).ns for f in self._frames.values())
        cutoff = earliest - self.imu_window_ns
        while self._imu and self._at(self._imu[0].meta).ns < cutoff:
            self._imu.popleft()

    def _finish_for_model(self, model_id: str, sequence: int) -> None:
        """모델의 사용 종료 또는 사용 전 폐기를 연속 해제 경계에 반영한다."""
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
        """순서대로 수용한 IMU 시각을 근거로 복구 불가능한 미사용 입력만 폐기한다."""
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
        with self._lock:
            if len(self._active) >= self.max_in_flight:
                return None
            for sequence, frame in self._frames.items():
                if sequence in self._started:
                    continue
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
