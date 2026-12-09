"""한 세션의 카메라 프레임을 모델 간에 공유하는 버퍼."""

from dataclasses import dataclass
from threading import RLock

from dilemma_zone.application.ports.camera.dto import CameraFrame
from dilemma_zone.application.ports.common.dto import Issue, ObservationMeta, TimePoint
from dilemma_zone.application.ports.model_inference.dto import ModelInput


@dataclass(frozen=True, slots=True, kw_only=True)
class SensorInputs:
    frames: tuple[CameraFrame, ...] = ()


@dataclass(frozen=True, slots=True)
class BufferSnapshot:
    frame_sequences: tuple[int, ...]
    active_sequences: tuple[int, ...]
    released_through: tuple[tuple[str, int], ...]


class InferenceInputBuffer:
    """모델이 같은 프레임을 사용하도록 입력을 보관한다.

    1. append()로 한 세션의 프레임을 추가한다.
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
        max_in_flight: int,
    ) -> None:
        if not session_id.strip() or not clock_id.strip():
            raise ValueError("buffer requires a session and common clock")
        if not model_ids or any(not m.strip() for m in model_ids):
            raise ValueError("buffer requires model IDs")
        if len(set(model_ids)) != len(model_ids):
            raise ValueError("model IDs must be unique")
        for limit in (max_frames, max_in_flight):
            if type(limit) is not int or limit <= 0:
                raise ValueError("buffer limits must be positive integers")
        if max_in_flight > max_frames:
            raise ValueError("in-flight limit cannot exceed frame capacity")
        self.session_id = session_id
        self.clock_id = clock_id
        self.model_ids = model_ids
        self.max_frames = max_frames
        self.max_in_flight = max_in_flight
        self._lock = RLock()
        self._frames: dict[int, CameraFrame] = {}
        self._active: dict[int, set[str]] = {}
        self._started: set[int] = set()
        self._done: dict[str, set[int]] = {m: set() for m in model_ids}
        self._released = dict.fromkeys(model_ids, 0)
        self._next_sequence = 1
        self._last_frame: ObservationMeta | None = None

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

    def append(self, inputs: SensorInputs, now: TimePoint) -> tuple[Issue, ...]:
        """프레임을 저장하고 거절 사유를 반환한다."""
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

        return tuple(issues)

    def acquire(self) -> ModelInput | None:
        """동시 처리 한도 안에서 다음 프레임을 확보한다."""
        with self._lock:
            if len(self._active) >= self.max_in_flight:
                return None
            for sequence, frame in self._frames.items():
                if sequence in self._started:
                    continue
                self._started.add(sequence)
                self._active[sequence] = set(self.model_ids)
                return ModelInput(sequence=sequence, frame=frame)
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
                active_sequences=tuple(self._active),
                released_through=tuple(self._released.items()),
            )
