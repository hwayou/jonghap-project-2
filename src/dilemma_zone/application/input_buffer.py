"""Bounded shared inputs with one completion boundary per model."""

from collections import deque
from dataclasses import dataclass
from threading import RLock

from .contracts import (
    ImageFrame,
    ImuSample,
    Issue,
    ModelInput,
    ObservationMeta,
    SensorInputs,
    TimePoint,
)


@dataclass(frozen=True, slots=True)
class BufferSnapshot:
    frame_sequences: tuple[int, ...]
    imu_count: int
    active_sequences: tuple[int, ...]
    released_through: tuple[tuple[str, int], ...]


class InputBuffer:
    """Reject new inputs at capacity; never evict frames still needed by a model.

    Limits and the IMU lookback window are injected, not production defaults.
    A model must stop using an input before complete() is called for that model.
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
        self._frames: dict[int, ImageFrame] = {}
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
            self._done[model_id].add(sequence)
            boundary = self._released[model_id]
            while boundary + 1 in self._done[model_id]:
                boundary += 1
                self._done[model_id].remove(boundary)
            self._released[model_id] = boundary
            if not pending:
                del self._active[sequence]
            common = min(self._released.values())
            for old in tuple(self._frames):
                if old <= common:
                    del self._frames[old]
                    self._started.discard(old)
            self._trim_imu()

    def snapshot(self) -> BufferSnapshot:
        with self._lock:
            return BufferSnapshot(
                frame_sequences=tuple(self._frames),
                imu_count=len(self._imu),
                active_sequences=tuple(self._active),
                released_through=tuple(self._released.items()),
            )
