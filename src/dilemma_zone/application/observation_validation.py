"""판정에 사용할 관측의 시각·출처·값을 검증하는 앱 내부 로직."""

from math import isfinite
from typing import TypeVar

from dilemma_zone.application.driving_state import DrivingState
from dilemma_zone.application.policies import ValidationPolicy
from dilemma_zone.application.ports.common.dto import Issue, Observation, TimePoint

T = TypeVar("T")


class ObservationValidator:
    """판정에 사용할 관측의 세션·시각·값을 검증한다.

    Attributes:

        [정책·설정]
        policy: 관측 유효성 검증 기준
    """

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
