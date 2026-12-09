"""정차 출발을 기준으로 고정 장착 IMU의 전방 가속도를 적분한다."""

import logging
from collections.abc import Callable
from dataclasses import replace
from math import expm1, hypot, isfinite
from time import monotonic_ns
from typing import Any

from dilemma_zone.adapter_plugins import AdapterContext
from dilemma_zone.adapters.outbound.accelerometer import ReadAccelerationsPort, Vector3
from dilemma_zone.application.ports.common.dto import Issue, Observation, ObservationMeta
from dilemma_zone.application.ports.speed.port import ReadSpeedObservationPort

from .onnx import UnavailableSpeed

_CALIBRATING = Issue(code="imu_calibrating", detail="keep vehicle stopped for initial speed and bias")
_LOST = Issue(code="imu_speed_reference_lost", detail="restart at a known standstill")
_STOP_PENDING = Issue(code="imu_stop_unconfirmed", detail="waiting for sustained standstill")


class InertialSpeed:
    def __init__(self, context: AdapterContext, reader: ReadAccelerationsPort) -> None:
        self.reader = reader
        self.clock = context.clock
        self.session_id = context.session_id
        axis = context.options.get("forward_axis", "z")
        if not isinstance(axis, str) or axis not in ("x", "y", "z", "-x", "-y", "-z"):
            raise ValueError("forward_axis requires x, y, z, -x, -y or -z")
        self.axis = axis[-1]
        self.sign = -1 if axis.startswith("-") else 1

        def positive(key: str, default: float) -> float:
            value = context.options.get(key, default)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{key} must be a positive number")
            if not isfinite(value) or value <= 0:
                raise ValueError(f"{key} must be finite and positive")
            return float(value)

        self.tau = positive("accel_filter_tau_s", 0.15)
        self.quiet_accel = positive("quiet_accel_mps2", 0.15)
        self.initial_hold_ns = round(positive("initial_calibration_s", 1.0) * 1e9)
        self.hold_ns = round(positive("stationary_hold_s", 5.0) * 1e9)
        self.max_gap_ns = round(positive("max_imu_gap_s", 0.25) * 1e9)
        self.previous: ObservationMeta | None = None
        self.bias: float | None = None
        self.filtered = 0.0
        self.velocity = 0.0
        self.stopped = False
        self.lost = False
        self.quiet_since: int | None = None
        self.calibration_sum = 0.0
        self.calibration_count = 0
        self.low = self.high = 0.0
        self.log_samples: Callable[[list[tuple[Any, ...]]], None] | None = None
        self.pre_zero: float | None = None

    def _stable_bias(self, ns: int, raw: float, hold_ns: int) -> float | None:
        if self.quiet_since is None or (
            max(self.high, self.filtered) - min(self.low, self.filtered) > 2 * self.quiet_accel
        ):
            self.quiet_since = ns
            self.calibration_sum = 0.0
            self.calibration_count = 0
            self.low = self.high = self.filtered
        self.low = min(self.low, self.filtered)
        self.high = max(self.high, self.filtered)
        self.calibration_sum += raw
        self.calibration_count += 1
        if ns - self.quiet_since < hold_ns:
            return None
        return self.calibration_sum / self.calibration_count

    def _zero_speed(self, bias: float) -> None:
        self.pre_zero = self.velocity
        self.bias = self.filtered = bias
        self.velocity = 0.0
        self.stopped = True
        self.quiet_since = None

    def _step(self, sample: Observation[Vector3]) -> bool:
        meta, v = sample.meta, sample.value
        aligned = meta.aligned_at or meta.source_at
        if (
            v is None or sample.issues or meta.session_id != self.session_id
            or aligned.clock_id != meta.received_at.clock_id or aligned.ns > meta.received_at.ns
        ):
            return False
        ns = meta.source_at.ns
        last = self.previous
        gap = 0 if last is None else ns - last.source_at.ns
        if last is not None:
            changed = (
                meta.provider_id != last.provider_id or meta.source_at.clock_id != last.source_at.clock_id
                or meta.origin != last.origin or meta.configuration_id != last.configuration_id
                or meta.calibration_id != last.calibration_id
            )
            if changed or gap > self.max_gap_ns or gap < -self.max_gap_ns:
                self.lost = self.bias is not None
                self.quiet_since = None
                gap = 0
            elif gap <= 0 or meta.record_id == last.record_id:
                return False
        self.previous = meta
        if self.lost:
            return True

        dt = gap / 1e9
        raw = self.sign * getattr(v, self.axis)
        old_filtered = self.filtered
        gain = -expm1(-dt / self.tau) if gap else 1.0
        self.filtered += gain * (raw - old_filtered)
        if self.bias is None:
            if abs(hypot(v.x, v.y, v.z) - 9.81) > 0.75:
                self.quiet_since = None
                return True
            bias = self._stable_bias(ns, raw, self.initial_hold_ns)
            if bias is not None:
                self._zero_speed(bias)
            return True

        accel = self.filtered - self.bias
        quiet = abs(accel) <= self.quiet_accel
        if self.stopped and quiet:
            return True
        self.stopped = False
        # 부호를 유지해 떨림의 양·음 성분이 상쇄되도록 하고 포트에서 속력으로 변환한다.
        self.velocity += (old_filtered - self.bias + accel) * 0.5 * dt
        # 안정 구간은 기존 영점이나 적분 속력 대신 필터 출력의 변동폭으로 검사한다.
        bias = self._stable_bias(ns, raw, self.hold_ns)
        if bias is not None:
            self._zero_speed(bias)
        return True

    def read_speed(self) -> Observation[float] | None:
        samples = self.reader.read_accelerations()
        now = self.clock.now()
        fresh = False
        rows = []
        for sample in samples:
            at = sample.meta.aligned_at or sample.meta.source_at
            self.pre_zero = None
            accepted = (at.clock_id == now.clock_id and sample.meta.received_at.ns <= now.ns
                        and (self.bias is not None or now.ns - at.ns <= self.max_gap_ns)
                        and self._step(sample))
            if accepted:
                fresh = True
            if self.log_samples is not None:
                state = ("lost" if self.lost else "calibrating" if self.bias is None else
                         "stopped" if self.stopped else "moving")
                valid = accepted and state in {"stopped", "moving"}
                if state == "moving" and self.velocity == 0:
                    state = "stop_unconfirmed"
                v = sample.value
                rows.append((monotonic_ns(), sample.meta.record_id, sample.meta.source_at.ns, at.ns,
                             sample.meta.received_at.ns, v.x if v else None, v.y if v else None,
                             v.z if v else None, int(accepted), self.bias,
                             self.filtered-self.bias if valid else None,
                             (self.velocity if self.pre_zero is None else self.pre_zero) if valid else None,
                             abs(self.velocity) if valid and state != "stop_unconfirmed" else None, state))
        if rows and self.log_samples is not None:
            self.log_samples(rows)
        meta = self.previous
        if meta is None:
            return None
        at = meta.aligned_at or meta.source_at
        if self.clock.now().ns - at.ns > self.max_gap_ns:
            self.quiet_since = None
            if self.bias is not None:
                self.lost = True
        elif not fresh:
            return None
        issue = _LOST if self.lost else _CALIBRATING if self.bias is None else None
        if issue is None and self.velocity == 0 and not self.stopped:
            issue = _STOP_PENDING
        return Observation(
            meta=replace(meta, record_id=f"speed-{meta.record_id}", provider_id="imu-speed"),
            value=None if issue else abs(self.velocity),
            issues=(issue,) if issue else (),
        )


def build(context: AdapterContext) -> ReadSpeedObservationPort:
    if context.open_accelerometer is None:
        return UnavailableSpeed()
    try:
        reader = context.open_accelerometer()
    except (OSError, RuntimeError) as exc:
        logging.getLogger(__name__).warning("IMU speed unavailable: %s", exc)
        return UnavailableSpeed()
    return InertialSpeed(context, reader)
