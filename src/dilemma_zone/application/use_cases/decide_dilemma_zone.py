from dataclasses import replace
from math import isfinite

from dilemma_zone.application.driving_state import (
    DecisionDiagnostics,
    DilemmaZoneDecision,
    DrivingState,
    ScopeExit,
)
from dilemma_zone.application.observation_validation import (
    ObservationValidator,
    check_input_skew,
    complete_target,
    matches_signal,
    yellow_elapsed_ns,
)
from dilemma_zone.application.policies import (
    DilemmaParameters,
    SkewCheck,
    ValidationPolicy,
)
from dilemma_zone.application.ports.clock.port import ClockPort
from dilemma_zone.application.ports.common.dto import (
    DrivingContext,
    Issue,
    SignalColor,
    SignalState,
    SignalTiming,
    TimePoint,
)
from dilemma_zone.application.ports.deceleration.dto import DecelerationPolicy
from dilemma_zone.application.ports.deceleration.port import (
    ReadDecelerationValuePort,
)
from dilemma_zone.application.ports.dilemma_zone_conditions.dto import (
    DilemmaZoneInput,
    DilemmaZoneResult,
)
from dilemma_zone.application.ports.dilemma_zone_conditions.port import (
    CalculateDilemmaZoneConditionsPort,
)
from dilemma_zone.application.ports.evidence.dto import EvidenceRecord
from dilemma_zone.application.ports.evidence.port import EvidencePort
from dilemma_zone.application.ports.inbound import DecideDilemmaZonePort
from dilemma_zone.application.state_store import DrivingStateStore, record_evidence
from dilemma_zone.domain.notification_policy import NotificationPolicy
from dilemma_zone.domain.values import Judgement, classify_conditions


class DilemmaZoneDecisionService(DecideDilemmaZonePort):
    """관측과 정지·통과 조건, 알림 정책을 종합해 딜레마존 결정을 만든다.

    Attributes:

        [데이터 보관]
        store:               주행상태 및 판정결과 저장소

        [데이터 조회]
        clock:               앱의 현재 시각

        [판정 실행]
        algorithm:           정지·통과 조건 판정기
        deceleration_value_reader: 주행 맥락에 적용할 제동 감속도 정책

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
        algorithm: CalculateDilemmaZoneConditionsPort,
        deceleration_value_reader: ReadDecelerationValuePort,
        notification_policy: NotificationPolicy,
        validation: ValidationPolicy,
        parameters: DilemmaParameters,
        evidence: EvidencePort,
    ) -> None:
        self.store = store
        self.clock = clock
        self.algorithm = algorithm
        self.deceleration_value_reader = deceleration_value_reader
        self.notification_policy = notification_policy
        self.validation = validation
        self.parameters = parameters
        self.evidence = evidence
        self._failure_since: (
            tuple[DrivingContext | None, str | None, TimePoint] | None
        ) = None

    def decide(self) -> DrivingState:
        """현재 상태를 판정하고 결과를 반영·기록한다.

        1. 주행상태·현재 시각 조회
        2. 관측 및 도메인 규칙에 따른 판정
        3. 판정 결과 반영
        4. 판정 결과 로그 저장
        """
        with self.store.decision_lock:
            state = self.store.snapshot()
            now = self.clock.now()

            # 녹화 재생의 복구 기한은 현재 재생 위치에 둔다. 판정 게시 시각은 앱 시계다.
            frame = state.latest_frame
            recovery_at = (
                frame.meta.source_at if frame is not None and frame.meta.origin == "replay" else now
            )
            decision = self._apply_recovery_policy(self._make_decision(state, now), recovery_at)
            committed = self._publish_decision(decision, recovery_at)
            self._record_decision(decision, committed)
            return self.store.snapshot()

    def _publish_decision(self, decision: DilemmaZoneDecision, recovery_at: TimePoint) -> bool:
        """판정 결과를 반영하고 성공한 경우 판단불가 시작 시점을 갱신한다."""
        committed = self.store.publish_decision(decision)
        if committed:
            previous_failure = self._failure_since
            key = (decision.context, decision.yellow_event_id)
            if decision.judgement == Judgement.UNDETERMINED:
                if previous_failure is None or key != previous_failure[:2]:
                    self._failure_since = (*key, recovery_at)
            else:
                self._failure_since = None
        return committed

    def _record_decision(self, decision: DilemmaZoneDecision, committed: bool) -> None:
        """현재 상태와 판정을 기록하고 반영이 거절된 경우 사유를 남긴다."""
        record_evidence(
            self.store,
            self.evidence,
            EvidenceRecord(
                operation="decide",
                recorded_at=decision.decided_at,
                snapshot=self.store.snapshot(),
                decision=decision,
                issues=()
                if committed
                else (
                    Issue(
                        code="superseded_decision",
                        detail="new observations arrived during algorithm execution",
                    ),
                ),
            ),
        )

    def _apply_recovery_policy(
        self, decision: DilemmaZoneDecision, now: TimePoint
    ) -> DilemmaZoneDecision:
        """같은 주행 맥락·황색 사건의 복구 허용 시간을 넘기면 판단불가로 처리한다."""
        previous_failure = self._failure_since
        key = (decision.context, decision.yellow_event_id)
        if (
            decision.judgement not in (Judgement.UNDETERMINED, Judgement.OUT_OF_SCOPE)
            and previous_failure is not None
            and key == previous_failure[:2]
            and (
                previous_failure[2].clock_id != now.clock_id
                or not 0 <= now.ns - previous_failure[2].ns <= self.validation.recovery_window_ns
            )
        ):
            return replace(
                decision,
                judgement=Judgement.UNDETERMINED,
                notification=self.notification_policy.decide(Judgement.UNDETERMINED),
                issues=decision.issues
                + (
                    Issue(
                        code="recovery_window_exceeded",
                        detail="input recovery is outside the injected time window",
                    ),
                ),
            )
        return decision

    def _make_decision(
        self, state: DrivingState, now: TimePoint
    ) -> DilemmaZoneDecision:
        """관측 검증·판정 구간 확인·조건 계산 순서로 최종 결정을 만든다."""
        issues: list[Issue] = list(state.perception.issues)
        times: list[TimePoint] = []
        self._validate_model_inputs(state, now, issues, times)
        context, signal = self._read_driving_context(state, now, issues, times)
        event_id = signal.yellow_event_id if signal is not None else None
        valid_until_ns = now.ns + self.validation.max_age_ns
        calculation_inputs_checked = False
        skew: SkewCheck | None = None

        def finish(
            judgement: Judgement,
            request: DilemmaZoneInput | None = None,
            result: DilemmaZoneResult | None = None,
            *,
            scope_exit: ScopeExit | None = None,
        ) -> DilemmaZoneDecision:
            return DilemmaZoneDecision(
                observation_version=state.observation_version,
                context=context,
                yellow_event_id=event_id,
                decided_at=now,
                valid_until=TimePoint(clock_id=now.clock_id, ns=valid_until_ns),
                judgement=judgement,
                notification=self.notification_policy.decide(judgement),
                issues=tuple(issues),
                request=request,
                result=result,
                diagnostics=DecisionDiagnostics(
                    observations=request.observations
                    if request is not None
                    else state.observations,
                    calculation_inputs_checked=calculation_inputs_checked,
                    skew_ns=skew.ns if skew is not None else None,
                    skew_limit_ns=skew.limit_ns if skew is not None else None,
                    validation=self.validation,
                    parameters=self.parameters,
                    scope_exit=scope_exit,
                ),
            )

        if issues or signal is None or context is None:
            return finish(Judgement.UNDETERMINED)
        valid_until_ns = min(t.ns for t in times) + self.validation.max_age_ns
        signal_scope = self._check_signal_scope(signal, issues)
        if signal_scope is not None:
            return finish(
                signal_scope,
                scope_exit="non_yellow"
                if signal_scope == Judgement.OUT_OF_SCOPE
                else None,
            )

        calculation_inputs_checked = True
        calculation_input, yellow_ends_at_ns, skew = self._build_calculation_input(
            state, context, signal, now, issues, times
        )
        if yellow_ends_at_ns is None:
            return finish(Judgement.UNDETERMINED)
        if yellow_ends_at_ns <= now.ns:
            return finish(Judgement.OUT_OF_SCOPE, scope_exit="yellow_ended")
        if calculation_input is None:
            # A valid zero-distance observation is already outside this scope.
            if issues:
                return finish(Judgement.UNDETERMINED)
            return finish(Judgement.OUT_OF_SCOPE, scope_exit="at_stop_line")
        valid_until_ns = min(
            min(t.ns for t in times) + self.validation.max_age_ns,
            yellow_ends_at_ns - 1,
        )
        distance = calculation_input.observations.motion.distance
        if distance is not None and distance.meta.valid_until is not None:
            valid_until_ns = min(valid_until_ns, distance.meta.valid_until.ns)

        try:
            result = self._calculate_conditions(calculation_input)
        except Exception as exc:
            issues.append(
                Issue(code="algorithm_failed", detail=str(exc) or type(exc).__name__)
            )
            return finish(Judgement.UNDETERMINED, request=calculation_input)
        issues.extend(result.issues)
        return finish(
            classify_conditions(result.can_stop, result.can_pass),
            calculation_input,
            result,
        )

    def _validate_model_inputs(
        self,
        state: DrivingState,
        now: TimePoint,
        issues: list[Issue],
        times: list[TimePoint],
    ) -> None:
        """모델이 실제로 사용한 입력의 시계·미래 시각·유효기간을 검사한다."""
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

    def _read_driving_context(
        self,
        state: DrivingState,
        now: TimePoint,
        issues: list[Issue],
        times: list[TimePoint],
    ) -> tuple[DrivingContext | None, SignalState | None]:
        """진행 방향·신호 관측을 읽고 같은 주행 대상을 가리키는지 검사한다."""
        validator = ObservationValidator(self.validation)
        observations = state.observations
        context = validator.read(
            "direction", observations.direction, state, now, issues, times
        )
        signal = validator.read(
            "signal", observations.signal, state, now, issues, times
        )
        if not complete_target(context):
            issues.append(
                Issue(
                    code="unknown_context",
                    detail="approach, direction or target is unknown",
                )
            )
        if (
            context is not None
            and signal is not None
            and not matches_signal(context, signal)
        ):
            issues.append(
                Issue(
                    code="target_mismatch",
                    detail="signal does not apply to this approach and direction",
                )
            )
        return context, signal

    def _check_signal_scope(
        self, signal: SignalState, issues: list[Issue]
    ) -> Judgement | None:
        """황색이면 계속 진행하고, 그 외에는 범위 밖 또는 판단불가를 반환한다."""
        if signal.color in (SignalColor.RED, SignalColor.GREEN):
            return Judgement.OUT_OF_SCOPE
        if signal.color != SignalColor.YELLOW:
            issues.append(
                Issue(code="unknown_signal", detail="signal color is unknown")
            )
            return Judgement.UNDETERMINED
        return None

    def _build_calculation_input(
        self,
        state: DrivingState,
        context: DrivingContext,
        signal: SignalState,
        now: TimePoint,
        issues: list[Issue],
        times: list[TimePoint],
    ) -> tuple[DilemmaZoneInput | None, int | None, SkewCheck | None]:
        """계산 관측을 검증하고 알고리즘 입력과 황색 종료 시각(ns)을 구성한다.

        검증 실패는 사유를 남긴다. 황색 종료·거리 0은 사유 없이 요청을 생략한다.
        """
        validator = ObservationValidator(self.validation)
        observations = state.observations
        timing = validator.read(
            "timing", observations.timing, state, now, issues, times
        )
        speed_times: list[TimePoint] = []
        speed = validator.scalar(
            "speed", observations.speed, state, now, issues, speed_times
        )
        distance = validator.scalar(
            "distance",
            observations.motion.distance,
            state,
            now,
            issues,
            times,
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
        self._validate_calculation_targets(
            state, context, timing, distance, arrival, issues
        )
        yellow_age = yellow_elapsed_ns(observations.signal, now)
        if not signal.yellow_event_id or signal.yellow_started_at is None:
            issues.append(
                Issue(
                    code="unconfirmed_yellow_start",
                    detail="first yellow observation is not a confirmed transition",
                )
            )
        elif yellow_age is None:
            issues.append(
                Issue(
                    code="invalid_yellow_start",
                    detail="yellow transition time does not match the observation clock",
                )
            )
        skew = check_input_skew(
            times,
            observations.speed if speed is not None else None,
            self.validation.max_skew_ns,
            self.validation.max_speed_skew_ns,
        )
        times.extend(
            speed_times
        )  # 판정의 만료 시각은 속도의 실제 관측 시각까지 포함한다.
        if skew is not None and skew.exceeded:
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
            or yellow_age is None
            or signal.yellow_event_id is None
        ):
            return None, None, skew
        duration_ns = timing.yellow_duration_s * 1_000_000_000
        if not isfinite(duration_ns):
            issues.append(
                Issue(
                    code="invalid_timing",
                    detail="yellow duration cannot be represented",
                )
            )
            return None, None, skew
        yellow_ends_at_ns = now.ns + int(duration_ns) - yellow_age - signal.yellow_start_uncertainty_ns
        if yellow_ends_at_ns <= now.ns or distance == 0:
            return None, yellow_ends_at_ns, skew
        try:
            policy = self.deceleration_value_reader.read_deceleration_value(context)
            if not isinstance(policy, DecelerationPolicy):
                raise ValueError(
                    "provider returned a value outside the policy contract"
                )
        except Exception as exc:
            issues.append(
                Issue(
                    code="deceleration_policy_failed",
                    detail=str(exc) or type(exc).__name__,
                )
            )
            return None, yellow_ends_at_ns, skew
        calculation_input = DilemmaZoneInput(
            session_id=state.session_id,
            observation_version=state.observation_version,
            context=context,
            yellow_event_id=signal.yellow_event_id,
            decided_at=now,
            speed_mps=speed,
            distance_m=distance,
            arrival_time_s=arrival,
            acceleration_mps2=acceleration,
            yellow_remaining_s=(yellow_ends_at_ns - now.ns) / 1_000_000_000,
            parameters=self.parameters,
            deceleration_policy=policy,
            observations=observations,
            model_results=state.perception.results,
        )
        return calculation_input, yellow_ends_at_ns, skew

    def _validate_calculation_targets(
        self,
        state: DrivingState,
        context: DrivingContext,
        timing: SignalTiming | None,
        distance: float | None,
        arrival: float | None,
        issues: list[Issue],
    ) -> None:
        """거리·도착시간의 정지선과 황색 지속시간의 신호 대상이 일치하는지 검사한다."""
        observations = state.observations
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
        if timing is not None and not matches_signal(context, timing):
            issues.append(
                Issue(
                    code="target_mismatch",
                    detail="yellow duration applies to another signal",
                )
            )

    def _calculate_conditions(
        self, calculation_input: DilemmaZoneInput
    ) -> DilemmaZoneResult:
        """외부 알고리즘으로 정지·통과 조건을 계산하고 입력과의 대응을 검증한다."""
        result = self.algorithm.calculate(calculation_input)
        if not isinstance(result, DilemmaZoneResult):
            raise ValueError("algorithm returned a value outside its result contract")
        if (
            result.session_id != calculation_input.session_id
            or result.observation_version != calculation_input.observation_version
            or result.context != calculation_input.context
            or result.yellow_event_id != calculation_input.yellow_event_id
            or result.configuration_version != calculation_input.parameters.version
            or result.deceleration_policy_version
            != calculation_input.deceleration_policy.version
        ):
            raise ValueError(
                "algorithm result does not match "
                "the requested context, version or settings"
            )
        return result
