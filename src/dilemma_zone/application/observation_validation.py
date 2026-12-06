"""판정에 사용할 관측의 세션·시각·값을 검증한다."""

from math import isfinite
from typing import TypeVar

from dilemma_zone.application.driving_state import DrivingState
from dilemma_zone.application.policies import SkewCheck, ValidationPolicy
from dilemma_zone.application.ports.common.dto import (
    DrivingContext,
    Issue,
    Movement,
    Observation,
    SignalState,
    SignalTiming,
    TimePoint,
)
from dilemma_zone.application.ports.speed.dto import CenterFrameSpeed

T = TypeVar("T")


def complete_target(context: DrivingContext | None) -> bool:
    return bool(
        context
        and context.movement != Movement.UNKNOWN
        and context.approach_id
        and context.signal_id
        and context.stop_line_id
    )


def matches_signal(context: DrivingContext, signal: SignalState | SignalTiming) -> bool:
    return (
        signal.signal_id == context.signal_id
        and signal.movement == context.movement
        and (
            not isinstance(signal, SignalState)
            or signal.approach_id == context.approach_id
        )
    )


def check_speed_skew(
    delta_ns: int, speed: Observation[float], max_skew_ns: int, max_speed_skew_ns: int | None = None
) -> SkewCheck:
    """속도가 상대 관측보다 과거일 때만 중심 프레임 모델의 고유 지연을 허용한다."""
    if max_speed_skew_ns is not None:
        return SkewCheck(abs(delta_ns), max_speed_skew_ns)
    allowance = (
        speed.lookahead_ns
        if delta_ns > 0 and isinstance(speed, CenterFrameSpeed)
        else 0
    )
    return SkewCheck(abs(delta_ns), max_skew_ns + allowance)


def check_input_skew(
    times: list[TimePoint], speed: Observation[float] | None, max_skew_ns: int,
    max_speed_skew_ns: int | None = None,
) -> SkewCheck | None:
    """검증을 통과한 시각들만 비교한다. 속도 외 입력끼리의 시차 위반은 항상 보존한다."""
    if not times:
        return None
    first = min(t.ns for t in times)
    last = max(t.ns for t in times)
    ordinary = SkewCheck(last - first, max_skew_ns)
    if speed is None:
        return ordinary if len(times) >= 2 else None
    speed_ns = (speed.meta.aligned_at or speed.meta.source_at).ns
    if max_speed_skew_ns is not None:
        if ordinary.exceeded:
            return ordinary
        delta = max(abs(speed_ns - first), abs(last - speed_ns))
        return check_speed_skew(delta, speed, max_skew_ns, max_speed_skew_ns)
    if speed_ns < first:
        speed_skew = check_speed_skew(last - speed_ns, speed, max_skew_ns)
        if ordinary.exceeded and speed_skew.limit_ns > max_skew_ns:
            return ordinary
        return speed_skew
    return SkewCheck(max(last, speed_ns) - first, max_skew_ns)


def yellow_elapsed_ns(
    signal: Observation[SignalState] | None, now: TimePoint
) -> int | None:
    """녹화 전환은 영상 경과시간에 현재 프레임 수신 후 경과시간을 더한다."""
    if signal is None or signal.value is None or signal.value.yellow_started_at is None:
        return None
    start = signal.value.yellow_started_at
    if start.clock_id == now.clock_id:
        return now.ns - start.ns if start.ns <= now.ns else None
    meta = signal.meta
    aligned = meta.aligned_at
    if (
        meta.origin == "replay"
        and start.clock_id == meta.source_at.clock_id
        and start.ns <= meta.source_at.ns
        and aligned is not None
        and aligned.clock_id == now.clock_id
        and aligned.ns <= now.ns
    ):
        return meta.source_at.ns - start.ns + now.ns - aligned.ns
    return None


class ObservationValidator:
    """주어진 정책에 따라 판정에 사용할 관측을 검증한다."""

    def __init__(self, policy: ValidationPolicy) -> None:
        self.policy = policy

    def read(
        self,
        name: str,
        observation: Observation[T] | None,
        state: DrivingState,
        now: TimePoint,
        issues: list[Issue],
        times: list[TimePoint],
        *,
        required: bool = True,
    ) -> T | None:
        """유효한 관측값을 반환하고 측정 시각을 times에 추가한다.

        관측이 없거나 유효하지 않으면 None을 반환한다. 필수 관측인 경우에만
        issues에 실패 사유를 추가한다.
        """
        errors: list[Issue] = []
        at: TimePoint | None = None
        if observation is None:
            errors.append(Issue(code="missing_input", detail=name))
        else:
            errors.extend(observation.issues)
            if observation.value is None:
                errors.append(Issue(code="missing_input", detail=name))
            meta = observation.meta
            if meta.session_id != state.session_id:
                errors.append(Issue(code="session_mismatch", detail=name))
            at = meta.aligned_at
            if at is None and meta.source_at.clock_id == now.clock_id:
                at = meta.source_at
            if (
                at is None
                or at.clock_id != now.clock_id
                or meta.received_at.clock_id != now.clock_id
            ):
                errors.append(Issue(code="clock_mismatch", detail=name))
            elif (
                at.ns > now.ns
                or meta.received_at.ns > now.ns
                or at.ns > meta.received_at.ns
            ):
                errors.append(Issue(code="future_input", detail=name))
            elif now.ns - at.ns > self.policy.max_age_ns:
                errors.append(Issue(code="expired_input", detail=name))
        if errors:
            if required:
                issues.extend(errors)
            return None
        assert observation is not None and at is not None
        times.append(at)
        return observation.value

    def scalar(
        self,
        name: str,
        observation: Observation[float] | None,
        state: DrivingState,
        now: TimePoint,
        issues: list[Issue],
        times: list[TimePoint],
        *,
        required: bool = True,
        signed: bool = False,
    ) -> float | None:
        """유효한 수치와 측정 시각만 채택한다. 음수는 signed=True일 때만 허용한다.

        유한한 수만 허용하며 bool은 제외한다. 검증에 실패하면 None을 반환하고
        필수 관측인 경우에만 issues에 사유를 남긴다.
        """
        scalar_times: list[TimePoint] = []
        value = self.read(
            name, observation, state, now, issues, scalar_times, required=required
        )
        if value is not None and (
            isinstance(value, bool)
            or not isinstance(value, (float, int))
            or not isfinite(value)
            or (not signed and value < 0)
        ):
            if required:
                issues.append(Issue(code="invalid_value", detail=name))
            return None
        if value is not None:
            times.extend(scalar_times)
        return value
