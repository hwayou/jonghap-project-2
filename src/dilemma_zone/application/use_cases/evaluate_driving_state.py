from dataclasses import replace
from math import isfinite

from dilemma_zone.application.contracts import (
    Assessment,
    DecelerationPolicy,
    DilemmaParameters,
    DilemmaZoneInput,
    DilemmaZoneResult,
    DrivingContext,
    DrivingState,
    EvidenceRecord,
    Issue,
    Movement,
    SignalColor,
    TimePoint,
    ValidationPolicy,
)
from dilemma_zone.application.observation_validation import ObservationValidator
from dilemma_zone.application.ports.inbound import EvaluateDrivingStatePort
from dilemma_zone.application.ports.outbound import (
    ClockPort,
    EvaluateDilemmaZonePort,
    EvidencePort,
    ReadDecelerationPolicyPort,
)
from dilemma_zone.application.state import DrivingStateStore, record_evidence
from dilemma_zone.domain.notification_policy import NotificationPolicy
from dilemma_zone.domain.values import Judgement, classify_conditions


class EvaluateDrivingStateService(EvaluateDrivingStatePort):
    """관측을 검증하고 외부 판정 결과에 내부 알림 정책을 적용한다.

    Attributes:

        [데이터 보관]
        store:               주행상태 및 판정결과 저장소

        [데이터 조회]
        clock:               앱의 현재 시각

        [판정 실행]
        algorithm:           정지·통과 조건 판정기
        deceleration_policy_reader: 주행 맥락에 적용할 제동 감속도 정책

        [정책·설정]
        notification_policy: 판정 결과에 따른 알림 결정 정책
        validation:          관측 유효성 및 복구 허용 기준
        parameters:          판정 계산에 필요한 매개변수

        [처리 기록]
        evidence:            결과 및 실패 로그 기록기

        [복구 추적]
        _failure_since:      판단불가가 시작된 주행 맥락·황색 사건·시각
    """

    def __init__(
        self,
        *,
        store: DrivingStateStore,
        clock: ClockPort,
        algorithm: EvaluateDilemmaZonePort,
        deceleration_policy_reader: ReadDecelerationPolicyPort,
        notification_policy: NotificationPolicy,
        validation: ValidationPolicy,
        parameters: DilemmaParameters,
        evidence: EvidencePort,
    ) -> None:
        self.store = store
        self.clock = clock
        self.algorithm = algorithm
        self.deceleration_policy_reader = deceleration_policy_reader
        self.notification_policy = notification_policy
        self.validation = validation
        self.parameters = parameters
        self.evidence = evidence
        self._failure_since: (
            tuple[DrivingContext | None, str | None, TimePoint] | None
        ) = None

    def _calculate(self, state: DrivingState, now: TimePoint) -> Assessment:
        validator = ObservationValidator(self.validation)
        observations = state.observations
        issues: list[Issue] = list(state.perception.issues)
        times: list[TimePoint] = []
        for model_result in state.perception.results:
            at = model_result.input_at
            name = f"model_input: {model_result.model_id}"
            if at.clock_id != now.clock_id:
                issues.append(Issue(code="clock_mismatch", detail=name))
            elif at.ns > now.ns:
                issues.append(Issue(code="future_input", detail=name))
            elif now.ns - at.ns > self.validation.max_age_ns:
                issues.append(Issue(code="expired_input", detail=name))
            else:
                times.append(at)
        context = validator.read(
            "direction", observations.direction, state, now, issues, times
        )
        signal = validator.read(
            "signal", observations.signal, state, now, issues, times
        )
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

        timing = validator.read(
            "timing", observations.timing, state, now, issues, times
        )
        speed = validator.scalar("speed", observations.speed, state, now, issues, times)
        distance = validator.scalar(
            "distance", observations.motion.distance, state, now, issues, times
        )
        arrival = validator.scalar(
            "arrival_time",
            observations.motion.arrival_time,
            state,
            now,
            issues,
            times,
            required=self.validation.require_arrival_time,
        )
        acceleration = validator.scalar(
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
        try:
            policy = self.deceleration_policy_reader.read_policy(context)
            if not isinstance(policy, DecelerationPolicy):
                raise ValueError("provider returned a value outside the policy contract")
        except Exception as exc:
            issues.append(
                Issue(
                    code="deceleration_policy_failed",
                    detail=str(exc) or type(exc).__name__,
                )
            )
            return finish(Judgement.UNDETERMINED)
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
            deceleration_policy=policy,
            observations=observations,
            model_results=state.perception.results,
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
                or result.deceleration_policy_version != request.deceleration_policy.version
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

    def evaluate(self) -> DrivingState:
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
