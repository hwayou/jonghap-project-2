"""지연된 영상 속도를 보정하고, 최신 프레임의 속도를 1초 간격으로 예측한다."""

import logging
from collections import deque
from dataclasses import replace
from math import hypot, isfinite

from dilemma_zone.adapter_plugins import AdapterContext, load_adapter_factory
from dilemma_zone.adapters.outbound.accelerometer import ReadAccelerationsPort, Vector3
from dilemma_zone.application.ports.camera.dto import CameraFrame
from dilemma_zone.application.ports.clock.port import ClockPort
from dilemma_zone.application.ports.common.dto import (
    Issue,
    Observation,
    ObservationMeta,
)
from dilemma_zone.application.ports.speed.dto import (
    FilteredSpeed,
    SpeedEstimationInput,
    SpeedWindowSpec,
)

from ._kalman import SpeedState
from ._window import WindowModel, WindowSpeedReader, same_camera

_log = logging.getLogger(__name__)


def _ns(meta: ObservationMeta) -> int:
    return (meta.aligned_at or meta.source_at).ns


class VisualImuSpeed:
    """IMU와 영상 보정은 호출자가 직렬화하고, 영상 모델 실행은 독립 워커가 맡는다."""

    def __init__(
        self,
        visual: WindowModel,
        reader: ReadAccelerationsPort | None,
        clock: ClockPort,
        *,
        forward_axis: str,
        rest_accel_mps2: float | None,
        max_gap_s: float,
        max_anchor_age_s: float,
        max_imu_anchor_age_s: float | None = None,
        speed_std_mps: float = 1.0,
        accel_std_mps2: float = 0.5,
        jerk_density: float = 1.0,
    ) -> None:
        if forward_axis not in ("x", "y", "z", "-x", "-y", "-z"):
            raise ValueError("forward_axis requires x, y, z, -x, -y or -z")
        if rest_accel_mps2 is not None and not isfinite(rest_accel_mps2):
            raise ValueError("rest_accel_mps2 must be finite")
        if not all(
            isfinite(v) and v > 0
            for v in (
                max_gap_s,
                max_anchor_age_s,
                speed_std_mps,
                accel_std_mps2,
                jerk_density,
            )
        ):
            raise ValueError(
                "speed filter noise and time limits must be finite and positive"
            )
        self.visual, self.reader, self.clock = visual, reader, clock
        self.axis = forward_axis[-1]
        self.sign = -1 if forward_axis.startswith("-") else 1
        self.max_gap_ns = round(max_gap_s * 1e9)
        self.max_age_ns = round(max_anchor_age_s * 1e9)
        if max_imu_anchor_age_s is not None and (
            not isfinite(max_imu_anchor_age_s) or max_imu_anchor_age_s < max_anchor_age_s
        ):
            raise ValueError("max_imu_anchor_age_s must be finite and at least max_anchor_age_s")
        self.max_imu_age_ns = (
            round(max_imu_anchor_age_s * 1e9) if max_imu_anchor_age_s is not None else None
        )
        self.fixed_bias = rest_accel_mps2
        self.bias = self.fixed_bias
        self.calibration: deque[tuple[int, float]] = deque(maxlen=2048)
        self.history: deque[tuple[int, float, ObservationMeta]] = deque(maxlen=8192)
        self.anchor: Observation[float] | None = None
        self.latest: ObservationMeta | None = None
        self.posterior: SpeedState | None = None
        self.speed_variance = speed_std_mps**2
        self.accel_variance = accel_std_mps2**2
        self.jerk_density = jerk_density
        self.next_tick_ns = 0
        self.read_failed = False

    @property
    def window(self) -> SpeedWindowSpec:
        return self.visual.window

    def estimate_speed(self, request: SpeedEstimationInput) -> Observation[float]:
        return self.visual.estimate_speed(request)

    def _anchor_limit_ns(self, using_imu: bool) -> int:
        if using_imu and self.max_imu_age_ns is not None:
            return self.max_imu_age_ns
        return self.max_age_ns

    def _append(
        self, sample: Observation[Vector3], frame: ObservationMeta, now_ns: int
    ) -> None:
        meta, v = sample.meta, sample.value
        at = meta.aligned_at or meta.source_at
        if (
            v is None
            or not all(isfinite(x) for x in (v.x, v.y, v.z))
            or sample.issues
            or meta.session_id != frame.session_id
            or meta.origin != frame.origin
            or meta.provider_id != frame.provider_id
            or at.clock_id != (frame.aligned_at or frame.source_at).clock_id
            or meta.received_at.clock_id != at.clock_id
            or not at.ns <= meta.received_at.ns <= now_ns
        ):
            return
        ns = at.ns
        a = self.sign * getattr(v, self.axis)
        if self.history:
            prior_ns, _, prior_meta = self.history[-1]
            if ns <= prior_ns or meta.record_id == prior_meta.record_id:
                return
            if (
                ns - prior_ns > self.max_gap_ns
                or meta.source_at.clock_id != prior_meta.source_at.clock_id
            ):
                self.history.clear()
        if self.bias is None:
            # 시작 시 정차한 1초 구간에서 장착 기울기와 영점 편향을 함께 추정한다.
            if abs(hypot(v.x, v.y, v.z) - 9.81) > 0.75:
                self.calibration.clear()
                return
            if self.calibration:
                last_ns = self.calibration[-1][0]
                if ns <= last_ns:
                    return
                if ns - last_ns > self.max_gap_ns:
                    self.calibration.clear()
            self.calibration.append((ns, a))
            if ns - self.calibration[0][0] < 1_000_000_000:
                return
            values = [item[1] for item in self.calibration]
            self.calibration.clear()
            if max(values) - min(values) > 0.35:
                return
            self.bias = sum(values) / len(values)
        self.history.append((ns, a - self.bias, meta))
        while (
            len(self.history) > 1
            and self.history[1][0] < ns - self._anchor_limit_ns(True) - self.max_gap_ns
        ):
            self.history.popleft()

    @staticmethod
    def _motion_time(meta: ObservationMeta) -> int:
        # 파일을 실제보다 느리게 재생해도 차량 운동은 영상의 시간축을 따른다.
        return meta.source_at.ns if meta.origin == "replay" else _ns(meta)

    def _advance(
        self, state: SpeedState, start: int, end: int
    ) -> tuple[SpeedState, bool]:
        use_imu = (
            self.reader is not None
            and self.latest is not None
            and self.latest.origin != "replay"
            and len(self.history) >= 2
            and self.history[0][0] <= start
            and end - self.history[-1][0] <= self.max_gap_ns
        )
        used = False
        if use_imu:
            for ns, acceleration, _ in self.history:
                if ns <= start:
                    continue
                if ns > end:
                    break
                state = state.advance((ns - start) / 1e9, self.jerk_density)
                state = state.observe_acceleration(acceleration, self.accel_variance)
                start, used = ns, True
        return state.advance((end - start) / 1e9, self.jerk_density), used

    def _project(self) -> Observation[float] | None:
        anchor, frame = self.anchor, self.latest
        if anchor is None or frame is None or self.posterior is None:
            return None
        start, end = self._motion_time(anchor.meta), self._motion_time(frame)
        if end < start:
            return None
        meta = replace(
            frame,
            received_at=self.clock.now(),
            record_id=f"{anchor.meta.record_id}@{frame.record_id}",
            confidence=None,
            provider_id="visual-kalman-speed",
        )
        projected, used = self._advance(self.posterior, start, end)
        issues = (
            (Issue(code="expired_input", detail="visual speed anchor"),)
            if end - start > self._anchor_limit_ns(used)
            else ()
        )
        if used:
            meta = replace(meta, provider_id="visual-imu-speed")
        return FilteredSpeed(
            value=projected.velocity,
            meta=meta,
            visual_anchor=anchor.meta,
            variance_m2_s2=projected.vv,
            issues=issues,
        )

    def predict(self, frame: CameraFrame) -> Observation[float] | None:
        meta = frame.meta
        changed = self.latest is not None and (
            not same_camera(meta, self.latest)
            or _ns(meta) < _ns(self.latest)
            or meta.source_at.ns < self.latest.source_at.ns
        )
        if changed:
            self.history.clear()
            self.calibration.clear()
            self.bias = self.fixed_bias
            self.anchor = None
            self.posterior = None
            self.next_tick_ns = 0
        self.latest = meta
        if self.reader is not None:
            try:
                samples = self.reader.read_accelerations()
            except (OSError, RuntimeError, ValueError) as exc:
                if not self.read_failed:
                    _log.warning("IMU read failed: %s", exc)
                self.read_failed = True
                samples = ()
            else:
                self.read_failed = False
            now = self.clock.now().ns
            for sample in samples:
                self._append(sample, meta, now)
        if changed:
            return Observation(
                value=None,
                meta=meta,
                issues=(
                    Issue(
                        code="speed_source_changed",
                        detail="waiting for a new visual anchor",
                    ),
                ),
            )
        now_ns = self.clock.now().ns
        if self.anchor is None or now_ns < self.next_tick_ns:
            return None
        # 늦은 캡처에서는 지난 틱을 몰아 내보내지 않고 현재 프레임 한 건만 게시한다.
        self.next_tick_ns += (
            (now_ns - self.next_tick_ns) // 1_000_000_000 + 1
        ) * 1_000_000_000
        return self._project()

    def correct(
        self, anchor: Observation[float], reference: CameraFrame
    ) -> Observation[float] | None:
        if self.latest is None or not same_camera(reference.meta, self.latest):
            return None
        end = self._motion_time(reference.meta)
        if end > self._motion_time(self.latest):
            return None
        if anchor.value is None or anchor.issues:
            return anchor if self.anchor is None else None
        posterior = SpeedState(anchor.value, vv=self.speed_variance)
        if self.anchor is not None and self.posterior is not None:
            start = self._motion_time(self.anchor.meta)
            if end <= start:
                return None
            if end - start <= self._anchor_limit_ns(True):
                prior, used = self._advance(self.posterior, start, end)
                if end - start <= self._anchor_limit_ns(used):
                    posterior = prior.observe_speed(anchor.value, self.speed_variance)
        # 저장하는 사후분포의 기준은 가운데 프레임이다. 화면 예측을 다시 관측으로 쓰지 않는다.
        self.anchor, self.posterior = anchor, posterior
        self.next_tick_ns = self.clock.now().ns + 1_000_000_000
        return self._project()


def build(context: AdapterContext) -> WindowSpeedReader:
    if context.model_id is None:
        raise ValueError("visual_imu requires a video speed model")
    selection = context.options.get(
        "visual_adapter", "dilemma_zone.adapters.outbound.speed.onnx"
    )
    if not isinstance(selection, str):
        raise ValueError("visual_adapter requires a speed adapter path")
    factory = load_adapter_factory("speed", selection, config_dir=context.config_dir)
    if factory is build:
        raise ValueError("visual_adapter must select the underlying video estimator")
    visual = factory(context)
    if isinstance(visual, WindowSpeedReader):
        visual = visual.model
    if not isinstance(visual, WindowModel):
        raise ValueError("visual_adapter requires a video estimator")

    reader = None
    if context.open_accelerometer is not None:
        try:
            reader = context.open_accelerometer()
        except (RuntimeError, OSError) as exc:
            _log.warning(
                "accelerometer unavailable, using visual Kalman predictions: %s", exc
            )

    def number(key: str, default: float) -> float:
        value = context.options.get(key, default)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{key} must be numeric")
        return float(value)

    axis = context.options.get("forward_axis", "z")
    if not isinstance(axis, str):
        raise ValueError("forward_axis must be an axis name")
    fusion = VisualImuSpeed(
        visual,
        reader,
        context.clock,
        forward_axis=axis,
        rest_accel_mps2=number("rest_accel_mps2", 0)
        if "rest_accel_mps2" in context.options
        else None,
        max_gap_s=number("max_imu_gap_s", 0.15),
        max_anchor_age_s=number("max_anchor_age_s", 10),
        max_imu_anchor_age_s=number("max_imu_anchor_age_s", 10)
        if "max_imu_anchor_age_s" in context.options else None,
        speed_std_mps=number("speed_std_mps", 1.0),
        accel_std_mps2=number("accel_std_mps2", 0.5),
        jerk_density=number("jerk_density", 1.0),
    )
    return WindowSpeedReader(fusion, context)
