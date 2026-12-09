"""평면 도로에서 정지선까지의 거리와 도달시간을 추정한다."""

from dataclasses import replace
from importlib import import_module
from math import isfinite

from dilemma_zone.application.observation_validation import check_speed_skew
from dilemma_zone.application.ports.common.dto import (
    Issue,
    MotionObservations,
    Observation,
    ObservationMeta,
)
from dilemma_zone.application.ports.model_inference.dto import (
    ModelInput,
    PerceptionObservations,
)
from dilemma_zone.settings import ReplayApproach

from .._observations import approach_id, observation_meta
from ._distance_filter import StopLineDistanceFilter


def _arrival(
    request: ModelInput,
    profile: ReplayApproach,
    distance_m: float,
    meta: ObservationMeta,
) -> Observation[float]:
    speed = request.speed
    issue = None
    value = None
    if speed is None or speed.value is None or speed.issues:
        issue = Issue(code="missing_input", detail="speed required for arrival time")
    elif speed.meta.session_id != meta.session_id:
        issue = Issue(code="session_mismatch", detail="arrival speed")
    elif (
        type(speed.value) not in (float, int)
        or not isfinite(speed.value)
        or speed.value < 0
    ):
        issue = Issue(code="invalid_value", detail="arrival speed")
    elif speed.value == 0:
        issue = Issue(
            code="vehicle_stopped", detail="no finite arrival time at zero speed"
        )
    else:
        at, speed_at = (
            meta.aligned_at or meta.source_at,
            speed.meta.aligned_at or speed.meta.source_at,
        )
        if speed_at.clock_id != at.clock_id:
            issue = Issue(code="clock_mismatch", detail="distance and speed")
        else:
            deltas = [at.ns - speed_at.ns]
            if meta.source_at.clock_id == speed.meta.source_at.clock_id:
                deltas.append(meta.source_at.ns - speed.meta.source_at.ns)
            for delta in deltas:
                skew = check_speed_skew(delta, speed, profile.max_skew_ns, profile.max_speed_skew_ns)
                if skew.exceeded:
                    issue = Issue(
                        code="arrival_time_skew",
                        detail=f"speed/distance {skew.ns / 1e9:.3f}s > {skew.limit_ns / 1e9:g}s",
                    )
                    break
            else:
                value = distance_m / speed.value
    source = request.frame.meta
    provider = "replay-constant-speed-eta" if source.origin == "replay" else "constant-speed-eta"
    eta_meta = replace(
        observation_meta(source, "eta", provider, meta.target_id), valid_until=meta.valid_until
    )
    if speed is not None:
        eta_meta = replace(
            eta_meta, record_id=f"{eta_meta.record_id}@{speed.meta.record_id}"
        )
    return Observation(value=value, meta=eta_meta, issues=(issue,) if issue else ())


def road_observations(
    request: ModelInput,
    mask: bytes,
    width: int,
    height: int,
    profile: ReplayApproach,
    *,
    pixel_scale: float = 1.0,
    distance_filter: StopLineDistanceFilter | None = None,
) -> PerceptionObservations:
    np = import_module("numpy")
    source = request.frame.meta
    line_id = f"{approach_id(source)}-line"
    provider = "replay-flat-road-estimate" if source.origin == "replay" else "flat-road-estimate"
    meta = observation_meta(source, "distance", provider, line_id)
    if (width, height) != (request.frame.rgb.width, request.frame.rgb.height):
        raise ValueError("stop-line mask must use the original frame coordinates")
    x0, x1 = (round(x * width) for x in profile.lane_x)
    crop = np.frombuffer(mask, np.uint8).reshape(height, width)[:, x0:x1]
    min_pixels = max(1, round(12 * pixel_scale), round((x1 - x0) * 0.15))
    rows = np.flatnonzero(np.count_nonzero(crop == 1, axis=1) >= min_pixels)
    horizon = height * profile.horizon_y
    rows = rows[rows > horizon + 2 * pixel_scale]
    if not rows.size or np.any(np.diff(rows) > max(1, 12 * pixel_scale)):
        issue = (
            Issue(
                code="stop_line_not_found", detail="no supported stop-line band in lane"
            )
            if not rows.size
            else Issue(
                code="ambiguous_stop_line", detail="multiple separated stop-line bands"
            )
        )
        distance: Observation[float] = Observation(value=None, meta=meta, issues=(issue,))
    else:
        distance_m = max(
            0.0,
            profile.height_times_focal_m_px * pixel_scale / (float(rows[-1]) - horizon)
            - profile.front_offset_m,
        )
        distance = Observation(value=distance_m, meta=meta)
    if distance_filter is not None:
        distance = distance_filter.update(distance, source, (width, height, pixel_scale))
    arrival = (
        _arrival(request, profile, distance.value, distance.meta)
        if distance.value is not None
        else None
    )
    return PerceptionObservations(
        motion=MotionObservations(distance=distance, arrival_time=arrival)
    )
