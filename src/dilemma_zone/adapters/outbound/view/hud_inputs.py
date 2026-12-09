"""HUD의 현재 입력표와 판정 시각에 고정된 입력표를 만든다."""

from dataclasses import dataclass
from math import isfinite

from dilemma_zone.application.driving_state import DecisionDiagnostics, DrivingState
from dilemma_zone.application.observation_validation import (
    ObservationValidator,
    check_input_skew,
    complete_target,
    matches_signal,
    yellow_elapsed_ns,
)
from dilemma_zone.application.ports.common.dto import (
    DrivingObservations,
    Issue,
    Observation,
    ObservationMeta,
    SignalColor,
    TimePoint,
)


@dataclass(frozen=True, slots=True)
class InputRow:
    name: str
    value: str
    status: str
    age: str = ""


def elapsed(at: TimePoint | None, now: TimePoint) -> str:
    if at is None or at.clock_id != now.clock_id or at.ns > now.ns:
        return ""
    return f"{(now.ns - at.ns) / 1e9:.1f}s"


def sample_age(meta: ObservationMeta, now: TimePoint) -> str:
    return elapsed(meta.aligned_at or meta.source_at, now)


def issue_status(issues: list[Issue]) -> str:
    if not issues:
        return "OK"
    return {
        "expired_input": "STALE",
        "missing_input": "MISS",
        "session_mismatch": "MISMATCH",
        "clock_mismatch": "CLOCK",
        "future_input": "FUTURE",
        "signal_not_found": "MISS",
        "stop_line_not_found": "MISS",
        "predicted_stop_line_passed": "PASSED",
        "ambiguous_signal": "AMBIG",
        "ambiguous_stop_line": "AMBIG",
        "unsupported_signal": "UNKNOWN",
        "pending_signal_transition": "PENDING",
        "arrival_time_skew": "SKEW",
        "vehicle_stopped": "STOPPED",
    }.get(issues[0].code, "INVALID")


def input_rows(
    obs: DrivingObservations,
    state: DrivingState,
    now: TimePoint,
    validator: ObservationValidator,
    *,
    model_times: tuple[TimePoint, ...] = (),
    frozen: DecisionDiagnostics | None = None,
) -> tuple[InputRow, ...]:
    policy = validator.policy
    times = [
        at
        for at in model_times
        if at.clock_id == now.clock_id and 0 <= now.ns - at.ns <= policy.max_age_ns
    ]
    speed_times: list[TimePoint] = []
    checked = frozen is None or frozen.calculation_inputs_checked
    rows = []

    def inspect[T](
        name: str, observation: Observation[T] | None
    ) -> tuple[T | None, str, str]:
        issues: list[Issue] = []
        value = validator.read(name, observation, state, now, issues, times)
        age = sample_age(observation.meta, now) if observation else ""
        return value, issue_status(issues), age

    context, status, age = inspect("direction", obs.direction)
    target = obs.context
    value = (
        "--"
        if target is None
        else f"{target.movement.value.upper()} {target.signal_id or '?'}/{target.stop_line_id or '?'}"
    )
    if context is not None and not complete_target(context):
        status = "INCOMPLETE"
    rows.append(InputRow("TARGET", value, status, age))

    signal, status, age = inspect("signal", obs.signal)
    raw_signal = obs.signal.value if obs.signal else None
    if signal and context and not matches_signal(context, signal):
        status = "MISMATCH"
    elif signal and signal.color == SignalColor.UNKNOWN:
        status = "UNKNOWN"
    rows.append(
        InputRow(
            "SIGNAL",
            raw_signal.color.value.upper() if raw_signal else "--",
            status,
            age,
        )
    )

    start = raw_signal.yellow_started_at if raw_signal else None
    age_ns = yellow_elapsed_ns(obs.signal, now)
    event_age = f"{age_ns / 1e9:.1f}s" if age_ns is not None else ""
    if age_ns is not None and raw_signal and raw_signal.yellow_start_uncertainty_ns:
        oldest = age_ns + raw_signal.yellow_start_uncertainty_ns
        event_age = f"{age_ns / 1e9:.1f}-{oldest / 1e9:.1f}s"
    if signal and signal.color in (SignalColor.GREEN, SignalColor.RED):
        start_status = "N/A"
    elif status != "OK":
        start_status = status
    elif not raw_signal or not raw_signal.yellow_event_id or not start:
        start_status = "MISS"
    else:
        start_status = "OK" if event_age else "INVALID"
    rows.append(
        InputRow(
            "YELLOW START",
            f"{event_age} ago" if event_age else "--",
            start_status if checked else "SKIP",
        )
    )

    timing, status, age = inspect("timing", obs.timing)
    if timing and context and not matches_signal(context, timing):
        status = "MISMATCH"
    duration = obs.timing.value if obs.timing else None
    rows.append(
        InputRow(
            "YELLOW DURATION",
            f"{duration.yellow_duration_s:.1f} s" if duration else "--",
            status if checked else "SKIP",
            age,
        )
    )

    def number(
        name: str,
        field: str,
        observation: Observation[float] | None,
        unit: str,
        *,
        optional: bool = False,
        stop_line: bool = False,
    ) -> InputRow:
        issues: list[Issue] = []
        valid_value = validator.scalar(
            field,
            observation,
            state,
            now,
            issues,
            speed_times if field == "speed" else times,
            signed=field == "acceleration",
        )
        status = issue_status(issues)
        raw = observation.value if observation else None
        if optional and (not observation or raw is None) and status == "MISS":
            status = "OPT"
        if (
            valid_value is not None
            and stop_line
            and context
            and observation
            and observation.meta.target_id != context.stop_line_id
        ):
            status = "MISMATCH"
        text = "--"
        if (
            isinstance(raw, (int, float))
            and not isinstance(raw, bool)
            and isfinite(raw)
        ):
            text = f"{raw * 3.6 if field == 'speed' else raw:.1f} {unit}"
        if field == "speed" and observation is not None:
            if observation.meta.provider_id == "visual-kalman-speed":
                name = "SPEED KF"
            elif observation.meta.provider_id == "visual-imu-speed":
                name = "SPEED KF+IMU"
            elif observation.meta.provider_id == "imu-speed":
                name = "SPEED IMU"
        if (
            field == "distance"
            and observation is not None
            and observation.meta.provider_id == "stop-line-kalman-prediction"
        ):
            name = "STOP DIST KF"
        return InputRow(
            name,
            text,
            status if checked else "SKIP",
            sample_age(observation.meta, now) if observation else "",
        )

    rows.extend(
        (
            number("SPEED", "speed", obs.speed, "km/h"),
            number("STOP DIST", "distance", obs.motion.distance, "m", stop_line=True),
            number(
                "ARRIVAL TIME",
                "arrival_time",
                obs.motion.arrival_time,
                "s",
                optional=not policy.require_arrival_time,
                stop_line=True,
            ),
            number(
                "ACCEL",
                "acceleration",
                obs.motion.acceleration,
                "m/s2",
                optional=not policy.require_acceleration,
            ),
        )
    )
    skew = (
        frozen.skew
        if frozen
        else check_input_skew(
            times, obs.speed if speed_times else None, policy.max_skew_ns, policy.max_speed_skew_ns
        )
    )
    rows.append(
        InputRow(
            "TIME SKEW",
            f"{skew.ns / 1e9:.2f} / {skew.limit_ns / 1e9:g} s"
            if skew is not None
            else "--",
            ("FAIL" if skew.exceeded else "OK")
            if skew is not None
            else ("WAIT" if checked else "SKIP"),
        )
    )
    return tuple(rows)


def blocker_text(
    issue: Issue, diagnostics: DecisionDiagnostics | None, rows: tuple[InputRow, ...]
) -> str:
    if issue.code == "time_skew" and diagnostics and diagnostics.skew is not None:
        return f"Time skew: {diagnostics.skew.ns / 1e9:.2f}s > {diagnostics.skew.limit_ns / 1e9:g}s"
    field = {
        "direction": "Target",
        "signal": "Signal",
        "timing": "Yellow duration",
        "arrival_time": "Arrival time",
        "distance": "Stop distance",
        "acceleration": "Acceleration",
        "speed": "Speed",
    }.get(issue.detail, issue.detail)
    reason = {
        "missing_input": "missing",
        "expired_input": "stale",
        "invalid_value": "invalid",
        "clock_mismatch": "clock mismatch",
        "future_input": "future sample",
        "session_mismatch": "wrong session",
    }.get(issue.code)
    if reason:
        name = {
            "distance": "STOP DIST",
            "direction": "TARGET",
            "timing": "YELLOW DURATION",
            "acceleration": "ACCEL",
        }.get(issue.detail, issue.detail.replace("_", " ").upper())
        row = next((r for r in rows if r.name == name), None)
        measured = f" ({row.value})" if row and row.value != "--" else ""
        return f"{field}: {reason}{measured}"
    return {
        "unknown_context": "Approach / target not identified",
        "unconfirmed_yellow_start": "Yellow transition not confirmed",
        "predicted_stop_line_passed": "Stop line passed (estimated)",
        "recovery_window_exceeded": "Input recovery window exceeded",
    }.get(issue.code, f"{issue.code.replace('_', ' ')}: {issue.detail}")
