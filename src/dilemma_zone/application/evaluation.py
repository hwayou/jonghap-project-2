from dataclasses import replace
from math import isfinite
from typing import TypeVar

from dilemma_zone.domain.notification import NotificationPolicy
from dilemma_zone.domain.values import Judgement, classify_conditions

from .models import (
    Assessment,
    DilemmaParameters,
    DilemmaZoneInput,
    DilemmaZoneResult,
    DrivingContext,
    DrivingStateViewModel,
    EvidenceRecord,
    Issue,
    Movement,
    Observation,
    SignalColor,
    TimePoint,
    ValidationPolicy,
)
from .ports import ClockPort, EvaluateDilemmaZonePort, EvidencePort
from .viewmodel import ViewModelStore, record_evidence

T = TypeVar("T")


class EvaluateDrivingStateService:
    """UC-02. 외부 계산 결과에 내부 도메인 알림 정책을 적용한다."""

    def __init__(
        self,
        *,
        store: ViewModelStore,
        clock: ClockPort,
        algorithm: EvaluateDilemmaZonePort,
        notification_policy: NotificationPolicy,
        validation: ValidationPolicy,
        parameters: DilemmaParameters,
        evidence: EvidencePort,
    ) -> None:
        self.store = store
        self.clock = clock
        self.algorithm = algorithm
        self.notification_policy = notification_policy
        self.validation = validation
        self.parameters = parameters
        self.evidence = evidence
        self._failure_since: (
            tuple[DrivingContext | None, str | None, TimePoint] | None
        ) = None

    def _read(
        self,
        name: str,
        observation: Observation[T] | None,
        state: DrivingStateViewModel,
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
            elif now.ns - at.ns > self.validation.max_age_ns:
                errors.append(Issue(code="expired_input", detail=name))
        if errors:
            if required:
                issues.extend(errors)
            return None
        assert observation is not None and at is not None
        times.append(at)
        return observation.value

    def _scalar(
        self,
        name: str,
        observation: Observation[float] | None,
        state: DrivingStateViewModel,
        now: TimePoint,
        issues: list[Issue],
        times: list[TimePoint],
        *,
        required: bool = True,
        signed: bool = False,
    ) -> float | None:
        scalar_times: list[TimePoint] = []
        value = self._read(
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

    def _calculate(self, state: DrivingStateViewModel, now: TimePoint) -> Assessment:
        observations = state.observations
        issues: list[Issue] = []
        times: list[TimePoint] = []
        context = self._read(
            "direction", observations.direction, state, now, issues, times
        )
        signal = self._read("signal", observations.signal, state, now, issues, times)
        event_id = signal.yellow_event_id if signal is not None else None
        valid_until_ns = now.ns + self.validation.max_age_ns

        def finish(
            judgement: Judgement,
            request: DilemmaZoneInput | None = None,
            result: DilemmaZoneResult | None = None,
        ) -> Assessment:
            return Assessment(
                observation_version=state.observation_version,
                context=context,
                yellow_event_id=event_id,
                evaluated_at=now,
                valid_until=TimePoint(clock_id=now.clock_id, ns=valid_until_ns),
                judgement=judgement,
                notification=self.notification_policy.decide(judgement),
                issues=tuple(issues),
                request=request,
                result=result,
            )

        if (
            context is None
            or context.movement == Movement.UNKNOWN
            or not all((context.approach_id, context.signal_id, context.stop_line_id))
        ):
            issues.append(
                Issue(
                    code="unknown_context",
                    detail="approach, direction or target is unknown",
                )
            )
        if (
            context is not None
            and signal is not None
            and (
                signal.approach_id != context.approach_id
                or signal.signal_id != context.signal_id
                or signal.movement != context.movement
            )
        ):
            issues.append(
                Issue(
                    code="target_mismatch",
                    detail="signal does not apply to this approach and direction",
                )
            )
        if issues or signal is None or context is None:
            return finish(Judgement.UNDETERMINED)
        valid_until_ns = min(t.ns for t in times) + self.validation.max_age_ns
        if signal.color in (SignalColor.RED, SignalColor.GREEN):
            return finish(Judgement.OUT_OF_SCOPE)
        if signal.color != SignalColor.YELLOW:
            issues.append(
                Issue(code="unknown_signal", detail="signal color is unknown")
            )
            return finish(Judgement.UNDETERMINED)

        timing = self._read("timing", observations.timing, state, now, issues, times)
        speed = self._scalar("speed", observations.speed, state, now, issues, times)
        distance = self._scalar(
            "distance", observations.motion.distance, state, now, issues, times
        )
        arrival = self._scalar(
            "arrival_time",
            observations.motion.arrival_time,
            state,
            now,
            issues,
            times,
            required=self.validation.require_arrival_time,
        )
        acceleration = self._scalar(
            "acceleration",
            observations.motion.acceleration,
            state,
            now,
            issues,
            times,
            required=self.validation.require_acceleration,
            signed=True,
        )
        for name, observation, value in (
            ("distance", observations.motion.distance, distance),
            ("arrival_time", observations.motion.arrival_time, arrival),
        ):
            if (
                observation is not None
                and value is not None
                and observation.meta.target_id != context.stop_line_id
            ):
                issues.append(
                    Issue(code="target_mismatch", detail=f"{name}: stop line differs")
                )
        if timing is not None and (
            timing.signal_id != context.signal_id or timing.movement != context.movement
        ):
            issues.append(
                Issue(
                    code="target_mismatch",
                    detail="yellow duration applies to another signal",
                )
            )
        start = signal.yellow_started_at
        if not event_id or start is None:
            issues.append(
                Issue(
                    code="unconfirmed_yellow_start",
                    detail="first yellow observation is not a confirmed transition",
                )
            )
        elif start.clock_id != now.clock_id or start.ns > now.ns:
            issues.append(
                Issue(
                    code="invalid_yellow_start",
                    detail="yellow transition time does not match the judgement clock",
                )
            )
        if (
            times
            and max(t.ns for t in times) - min(t.ns for t in times)
            > self.validation.max_skew_ns
        ):
            issues.append(
                Issue(
                    code="time_skew",
                    detail="observations do not describe the same judgement time",
                )
            )
        if (
            issues
            or timing is None
            or speed is None
            or distance is None
            or start is None
            or event_id is None
        ):
            return finish(Judgement.UNDETERMINED)
        duration_ns = timing.yellow_duration_s * 1_000_000_000
        if not isfinite(duration_ns):
            issues.append(
                Issue(
                    code="invalid_timing",
                    detail="yellow duration cannot be represented",
                )
            )
            return finish(Judgement.UNDETERMINED)
        remaining_ns = start.ns + int(duration_ns) - now.ns
        if remaining_ns <= 0 or distance == 0:
            return finish(Judgement.OUT_OF_SCOPE)
        valid_until_ns = min(
            min(t.ns for t in times) + self.validation.max_age_ns,
            start.ns + int(duration_ns) - 1,
        )
        request = DilemmaZoneInput(
            session_id=state.session_id,
            observation_version=state.observation_version,
            context=context,
            yellow_event_id=event_id,
            evaluated_at=now,
            speed_mps=speed,
            distance_m=distance,
            arrival_time_s=arrival,
            acceleration_mps2=acceleration,
            yellow_remaining_s=remaining_ns / 1_000_000_000,
            parameters=self.parameters,
            observations=observations,
        )
        try:
            result = self.algorithm.evaluate(request)
            if not isinstance(result, DilemmaZoneResult):
                raise ValueError(
                    "algorithm returned a value outside its result contract"
                )
            if (
                result.session_id != request.session_id
                or result.observation_version != request.observation_version
                or result.context != request.context
                or result.yellow_event_id != request.yellow_event_id
                or result.configuration_version != request.parameters.version
            ):
                raise ValueError(
                    "algorithm result does not match the requested context, version or settings"
                )
        except Exception as exc:
            issues.append(
                Issue(code="algorithm_failed", detail=str(exc) or type(exc).__name__)
            )
            return finish(Judgement.UNDETERMINED, request=request)
        issues.extend(result.issues)
        return finish(
            classify_conditions(result.can_stop, result.can_pass), request, result
        )

    def evaluate(self) -> DrivingStateViewModel:
        with self.store.evaluation_lock:
            state = self.store.snapshot()
            now = self.clock.now()
            assessment = self._calculate(state, now)
            previous_failure = self._failure_since
            key = (assessment.context, assessment.yellow_event_id)
            if (
                assessment.judgement
                not in (Judgement.UNDETERMINED, Judgement.OUT_OF_SCOPE)
                and previous_failure is not None
                and key == previous_failure[:2]
                and (
                    previous_failure[2].clock_id != now.clock_id
                    or now.ns - previous_failure[2].ns
                    > self.validation.recovery_window_ns
                )
            ):
                assessment = replace(
                    assessment,
                    judgement=Judgement.UNDETERMINED,
                    notification=self.notification_policy.decide(
                        Judgement.UNDETERMINED
                    ),
                    issues=assessment.issues
                    + (
                        Issue(
                            code="recovery_window_exceeded",
                            detail="input recovery is outside the injected time window",
                        ),
                    ),
                )
            committed = self.store.publish_assessment(assessment)
            if committed:
                if assessment.judgement == Judgement.UNDETERMINED:
                    if previous_failure is None or key != previous_failure[:2]:
                        self._failure_since = (*key, now)
                else:
                    self._failure_since = None
            record_evidence(
                self.store,
                self.evidence,
                EvidenceRecord(
                    operation="evaluate",
                    recorded_at=now,
                    snapshot=self.store.snapshot(),
                    assessment=assessment,
                    issues=()
                    if committed
                    else (
                        Issue(
                            code="superseded_evaluation",
                            detail="new observations arrived during algorithm execution",
                        ),
                    ),
                ),
            )
            return self.store.snapshot()
