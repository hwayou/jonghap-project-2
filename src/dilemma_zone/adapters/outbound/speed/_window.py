"""Frame-driven implementation of the same pull interface used by hardware speed readers."""
import os
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import replace
from functools import partial
from math import isfinite
from pathlib import Path
from threading import Lock
from typing import Protocol, runtime_checkable

from dilemma_zone.adapter_plugins import AdapterContext, FrameInput
from dilemma_zone.application.ports.camera.dto import CameraFrame
from dilemma_zone.application.ports.common.dto import Issue, Observation, ObservationMeta
from dilemma_zone.application.ports.speed.dto import SpeedEstimationInput, SpeedWindowSpec
from dilemma_zone.application.run_stats import InferenceCount


def same_camera(a: ObservationMeta, b: ObservationMeta) -> bool:
    return (
        a.session_id == b.session_id
        and a.origin == b.origin
        and a.provider_id == b.provider_id
        and a.configuration_id == b.configuration_id
        and a.calibration_id == b.calibration_id
        and a.source_at.clock_id == b.source_at.clock_id
        and (a.aligned_at or a.source_at).clock_id
        == (b.aligned_at or b.source_at).clock_id
    )


@runtime_checkable
class WindowModel(Protocol):
    @property
    def window(self) -> SpeedWindowSpec: ...
    def estimate_speed(self, request: SpeedEstimationInput) -> Observation[float]: ...


@runtime_checkable
class FusedModel(WindowModel, Protocol):
    def predict(self, frame: CameraFrame) -> Observation[float] | None: ...
    def correct(self, anchor: Observation[float], reference: CameraFrame) -> Observation[float] | None: ...


class WindowSpeedReader:
    def __init__(self, model: WindowModel, context: AdapterContext) -> None:
        self.model = model
        self.clock = context.clock
        self.session_id = context.session_id
        path = context.options.get("model_path")
        self.model_path = context.config_dir / Path(path) if isinstance(path, str) else None
        self._fusion = model if isinstance(model, FusedModel) else None
        spec = model.window
        if not isinstance(spec, SpeedWindowSpec):
            raise ValueError("window predictor requires a SpeedWindowSpec")
        self._period = spec.period_ns
        self._frames: deque[CameraFrame] = deque(maxlen=2 * spec.radius + 1)
        self._next_ns = 0
        self._pending: SpeedEstimationInput | None = None
        self._latest: Observation[float] | None = None
        self._generation = 0
        self._last_start_ns: int | None = None
        self._interval = 0
        self._lock = Lock()
        self._pool: ThreadPoolExecutor | None = None
        self._scheduled = False
        self._future: Future[None] | None = None
        self._ready = 0
        self._count = InferenceCount()
        self.frames = FrameInput(self.offer, self.flush)

    def connect(self, stack: ExitStack, min_interval_ns: int, nice: int | None) -> None:
        self._interval = min_interval_ns
        if nice is not None and not hasattr(os, "setpriority"):
            raise ValueError("inference_worker_nice requires per-thread scheduling")
        initializer = partial(os.setpriority, os.PRIO_PROCESS, 0, nice) if nice is not None else None
        self._pool = stack.enter_context(ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="speed", initializer=initializer
        ))

    def read_speed(self) -> Observation[float] | None:
        with self._lock:
            current, self._latest = self._latest, None
            return current

    def window_stats(self) -> dict[str, int]:
        with self._lock:
            return {"ready": self._ready, **self._count.summary(self._ready)}

    def offer(self, frame: CameraFrame) -> None:
        meta = frame.meta
        if meta.session_id != self.session_id:
            return
        with self._lock:
            if self._frames:
                last = self._frames[-1].meta
                if not same_camera(meta, last) or meta.source_at.ns < last.source_at.ns:
                    self._frames.clear()
                    self._pending = None
                    self._latest = Observation(value=None, meta=meta, issues=(
                        Issue(code="speed_source_changed", detail="waiting for a new speed observation"),
                    ))
                    self._generation += 1
                    self._last_start_ns = None
            if self._fusion is not None:
                prediction = self._fusion.predict(frame)
                if prediction is not None:
                    self._latest = prediction
            at = meta.source_at.ns
            if self._frames and (meta.record_id == self._frames[-1].meta.record_id or at < self._next_ns):
                self._schedule()
                return
            if self._frames and at >= self._next_ns + self._period:
                self._frames.clear()
                self._pending = None
            if not self._frames:
                self._next_ns = at
            self._frames.append(frame)
            self._next_ns += self._period
            if len(self._frames) == self._frames.maxlen:
                self._pending = SpeedEstimationInput(frames=tuple(self._frames))
                self._ready += 1
            self._schedule()

    def _eligible(self) -> bool:
        if self._pending is None:
            return False
        last = self._last_start_ns
        return last is None or not 0 <= self.clock.now().ns - last < self._interval

    def _schedule(self) -> None:
        if self._future is not None and self._future.done():
            self._future.result()
        if not self._scheduled and self._eligible():
            assert self._pool is not None
            self._scheduled = True
            self._future = self._pool.submit(self._drain)

    def _drain(self) -> None:
        while True:
            with self._lock:
                if not self._eligible():
                    self._scheduled = False
                    return
                request = self._pending
                assert request is not None
                self._pending = None
                generation = self._generation
                self._last_start_ns = self.clock.now().ns
            meta = request.reference_frame.meta
            try:
                speed = self.model.estimate_speed(request)
                if (not isinstance(speed, Observation) or speed.meta.session_id != meta.session_id
                        or speed.meta.source_at != meta.source_at or speed.meta.aligned_at != meta.aligned_at
                        or speed.meta.origin != meta.origin):
                    raise ValueError("speed estimate must reference the center frame")
                if speed.value is not None and (type(speed.value) not in (float, int)
                                                 or not isfinite(speed.value) or speed.value < 0):
                    raise ValueError("speed estimate must be finite and nonnegative")
            except Exception as exc:
                speed = Observation(value=None, meta=replace(
                    meta, provider_id="speed", record_id=f"speed-{meta.record_id}", received_at=self.clock.now()
                ), issues=(Issue(code="speed_estimation_failed", detail=str(exc) or type(exc).__name__),))
            with self._lock:
                if speed.value is None or speed.issues:
                    self._count.failed += 1
                else:
                    self._count.succeeded += 1
                if generation != self._generation:
                    continue
                update = self._fusion.correct(speed, request.reference_frame) if self._fusion else speed
                if update is None:
                    continue
                self._latest = update
            if self.frames.updated is not None:
                self.frames.updated()

    def flush(self) -> None:
        with self._lock:
            future = self._future
        if future is not None:
            future.result()
