"""정지선까지의 거리와 거리 변화율을 추정한다."""

from dataclasses import dataclass, replace
from math import ceil, isfinite

from dilemma_zone.application.ports.common.dto import Issue, Observation, ObservationMeta

PREDICTED_DISTANCE_PROVIDER = "stop-line-kalman-prediction"
_MAX_PREDICTION_NS = 3_000_000_000
_DISTANCE_VARIANCE = 0.25  # m²
_ACCELERATION_DENSITY = 4.0  # 백색 가속도 과정 잡음의 스펙트럼 밀도 (m²/s³)


@dataclass(frozen=True, slots=True)
class _DistanceState:
    distance: float
    rate: float = 0.0
    # 거리와 변화율의 대칭 공분산 행렬.
    dd: float = _DISTANCE_VARIANCE
    dr: float = 0.0
    rr: float = 100.0

    def correct(self, measured: float, dt: float) -> "_DistanceState":
        predicted = self.distance + self.rate * dt
        dd = (
            self.dd + 2 * dt * self.dr + dt**2 * self.rr
            + _ACCELERATION_DENSITY * dt**3 / 3
        )
        dr = self.dr + dt * self.rr + _ACCELERATION_DENSITY * dt**2 / 2
        rr = self.rr + _ACCELERATION_DENSITY * dt
        innovation = measured - predicted
        variance = dd + _DISTANCE_VARIANCE
        return _DistanceState(
            predicted + dd / variance * innovation,
            self.rate + dr / variance * innovation,
            dd * _DISTANCE_VARIANCE / variance,
            dr * _DISTANCE_VARIANCE / variance,
            rr - dr**2 / variance,
        )


def _motion_time(meta: ObservationMeta) -> int:
    if meta.origin == "replay":
        return meta.source_at.ns
    return (meta.aligned_at or meta.source_at).ns


def _source(meta: ObservationMeta) -> tuple[str | None, ...]:
    return (
        meta.session_id,
        meta.origin,
        meta.provider_id,
        meta.configuration_id,
        meta.calibration_id,
        meta.target_id,
        meta.source_at.clock_id,
        (meta.aligned_at or meta.source_at).clock_id,
    )


class StopLineDistanceFilter:
    def __init__(self) -> None:
        self._latest: ObservationMeta | None = None
        self._geometry: tuple[int, int, float] | None = None
        self._anchor: Observation[float] | None = None
        self._state: _DistanceState | None = None

    def _clear(self) -> None:
        self._anchor = None
        self._state = None

    def update(
        self,
        distance: Observation[float],
        frame: ObservationMeta,
        geometry: tuple[int, int, float],
    ) -> Observation[float]:
        previous = self._latest
        now_ns = _motion_time(frame)
        if previous is not None and (
            self._geometry != geometry
            or _source(previous) != _source(frame)
            or now_ns <= _motion_time(previous)
            or frame.source_at.ns < previous.source_at.ns
        ):
            self._clear()
        self._latest, self._geometry = frame, geometry

        anchor = self._anchor
        gap_ns = now_ns - _motion_time(anchor.meta) if anchor is not None else 0
        if gap_ns > _MAX_PREDICTION_NS:
            self._clear()
            anchor = None

        measured = distance.value
        if measured is not None:
            if not isfinite(measured) or measured <= 0:
                self._clear()
                return distance
            if anchor is not None and anchor.value is not None:
                state = self._state or _DistanceState(anchor.value)
                self._state = state.correct(measured, gap_ns / 1e9)
            self._anchor = distance
            return distance

        if any(issue.code != "stop_line_not_found" for issue in distance.issues):
            self._clear()
            return distance
        state = self._state
        if anchor is None or anchor.value is None or state is None or state.rate > 0:
            return distance

        # 마지막 실측을 기준점으로 두고 칼만 필터에서 추정한 변화율만 적용한다.
        projected = anchor.value + state.rate * (gap_ns / 1e9)
        if not isfinite(projected):
            self._clear()
            return distance

        valid_gap_ns = _MAX_PREDICTION_NS
        if state.rate < 0 and anchor.value + state.rate * (_MAX_PREDICTION_NS / 1e9) <= 0:
            # 새 프레임이 없어도 0m에 닿는 시점에는 직전 예측값이 만료된다.
            valid_gap_ns = ceil(anchor.value / -state.rate * 1e9) - 1

        meta = distance.meta
        if projected <= 0 or gap_ns > valid_gap_ns:
            self._clear()
            return replace(
                distance,
                meta=replace(meta, provider_id=PREDICTED_DISTANCE_PROVIDER),
                issues=(Issue(code="predicted_stop_line_passed", detail="predicted distance reached zero"),),
            )
        at = meta.aligned_at or meta.source_at
        return Observation(
            value=projected,
            meta=replace(
                meta,
                provider_id=PREDICTED_DISTANCE_PROVIDER,
                valid_until=replace(at, ns=at.ns + valid_gap_ns - gap_ns),
            ),
        )
