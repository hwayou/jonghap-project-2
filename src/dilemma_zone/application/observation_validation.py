"""판정에 사용할 관측의 세션·시각·값을 검증한다."""

from math import isfinite
from typing import TypeVar

from dilemma_zone.application.driving_state import DrivingState
from dilemma_zone.application.policies import ValidationPolicy
from dilemma_zone.application.ports.common.dto import Issue, Observation, TimePoint

T = TypeVar("T")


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
