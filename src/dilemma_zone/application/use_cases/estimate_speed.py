"""촬영 시각으로 고른 최신 영상 구간에서 속도를 추정한다."""

from collections import deque
from dataclasses import replace
from math import isfinite
from threading import Lock

from dilemma_zone.application.ports.camera.dto import CameraFrame
from dilemma_zone.application.ports.clock.port import ClockPort
from dilemma_zone.application.ports.common.dto import Issue, Observation
from dilemma_zone.application.ports.evidence.dto import EvidenceRecord
from dilemma_zone.application.ports.evidence.port import EvidencePort
from dilemma_zone.application.ports.speed.dto import (
    SpeedEstimationInput,
    SpeedWindowSpec,
)
from dilemma_zone.application.ports.speed.port import (
    EstimateSpeedPort,
    MotionAidedSpeedPort,
)
from dilemma_zone.application.run_stats import RunStats
from dilemma_zone.application.state_store import DrivingStateStore, record_evidence


class EstimateSpeedService:
    def __init__(
        self,
        estimator: EstimateSpeedPort,
        store: DrivingStateStore,
        clock: ClockPort,
        evidence: EvidencePort,
        stats: RunStats | None = None,
    ) -> None:
        self.estimator = estimator
        self.store = store
        self.clock = clock
        self.evidence = evidence
        self.stats = stats
        spec = estimator.window
        if not isinstance(spec, SpeedWindowSpec):
            raise ValueError("video speed inference requires a SpeedWindowSpec")
        self._period = spec.period_ns
        self._frames: deque[CameraFrame] = deque(maxlen=2 * spec.radius + 1)
        self._next_ns = 0
        self._pending: SpeedEstimationInput | None = None
        self._session_id = store.snapshot().session_id
        self._capture_lock = Lock()
        self._inference_lock = Lock()
        self._fusion = (
            estimator if isinstance(estimator, MotionAidedSpeedPort) else None
        )
        self._generation = 0

    def offer(self, frame: CameraFrame) -> None:
        """매 캡처에서 속도를 전파하고 모델 입력은 지정한 간격으로 보관한다."""
        meta = frame.meta
        if meta.session_id != self._session_id:
            return
        at = meta.source_at
        with self._capture_lock:
            if self._fusion is not None:
                prediction = self._fusion.predict(frame)
                if prediction is not None:
                    self.store.publish_speed(prediction)
            if self._frames:
                last = self._frames[-1].meta
                same_source = (
                    meta.provider_id == last.provider_id
                    and meta.origin == last.origin
                    and meta.configuration_id == last.configuration_id
                    and meta.calibration_id == last.calibration_id
                    and at.clock_id == last.source_at.clock_id
                    and at.ns >= last.source_at.ns
                )
                if not same_source:
                    self._generation += 1
                if same_source and (
                    meta.record_id == last.record_id or at.ns < self._next_ns
                ):
                    return
                if not same_source or at.ns >= self._next_ns + self._period:
                    self._frames.clear()
                    self._pending = None
            if not self._frames:
                self._next_ns = at.ns
            self._frames.append(frame)
            self._next_ns += self._period
            if len(self._frames) == self._frames.maxlen:
                self._pending = SpeedEstimationInput(frames=tuple(self._frames))
                if self.stats is not None:
                    self.stats.speed_windows_ready += 1

    def estimate_latest(self) -> bool:
        """완성된 최신 구간을 한 번 처리한다. 추론 중에도 캡처는 계속된다."""
        with self._inference_lock:
            with self._capture_lock:
                request, self._pending = self._pending, None
                generation = self._generation
            if request is None:
                return False
            meta = request.reference_frame.meta
            try:
                speed = self.estimator.estimate_speed(request)
                if (
                    not isinstance(speed, Observation)
                    or speed.meta.session_id != meta.session_id
                    or speed.meta.source_at != meta.source_at
                    or speed.meta.aligned_at != meta.aligned_at
                    or speed.meta.origin != meta.origin
                ):
                    raise ValueError("speed estimate must reference the center frame")
                value = speed.value
                if value is not None and (
                    isinstance(value, bool) or not isfinite(value) or value < 0
                ):
                    raise ValueError("speed estimate must be finite and nonnegative")
            except Exception as exc:
                speed = Observation(
                    value=None,
                    meta=replace(
                        meta,
                        record_id=f"speed-{meta.record_id}",
                        provider_id="speed",
                        received_at=self.clock.now(),
                    ),
                    issues=(
                        Issue(
                            code="speed_estimation_failed",
                            detail=str(exc) or type(exc).__name__,
                        ),
                    ),
                )
            if self.stats is not None:
                if speed.value is None or speed.issues:
                    self.stats.speed.failed += 1
                else:
                    self.stats.speed.succeeded += 1
            with self._capture_lock:
                if generation != self._generation:
                    return False
                update = (
                    self._fusion.correct(speed, request.reference_frame)
                    if self._fusion is not None
                    else speed
                )
                state = (
                    self.store.publish_speed(update)
                    if update is not None
                    else self.store.snapshot()
                )
            now = self.clock.now()
            record_evidence(
                self.store,
                self.evidence,
                EvidenceRecord(
                    operation="estimate_speed",
                    recorded_at=now,
                    snapshot=state,
                    issues=speed.issues,
                ),
            )
            return True
