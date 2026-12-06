import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError, replace
from unittest.mock import Mock, patch

from simulation_fixtures import (
    InjectedConditionCalculator,
    ManualClock,
    MemoryEvidence,
    MemoryNotifications,
    MemoryOutput,
    ReplayObservations,
    SyntheticCamera,
    SyntheticImu,
    injected_models,
    synthetic_observations,
)

from dilemma_zone.adapters.inbound.runtime.driving import DrivingRuntime
from dilemma_zone.adapters.outbound.deceleration.fixed import FixedDecelerationAdapter
from dilemma_zone.adapters.outbound.model_inference.traffic._target import SignalTargetTracker
from dilemma_zone.application.driving_state import DrivingState
from dilemma_zone.application.inference_input_buffer import InferenceInputBuffer
from dilemma_zone.application.policies import (
    DeliveryPolicy,
    DilemmaParameters,
    ValidationPolicy,
)
from dilemma_zone.application.ports.camera.dto import CameraFrame
from dilemma_zone.application.ports.common.dto import (
    DrivingObservations,
    Issue,
    MotionObservations,
    Movement,
    Observation,
    SignalColor,
    TimePoint,
)
from dilemma_zone.application.ports.deceleration.dto import DecelerationPolicy
from dilemma_zone.application.ports.dilemma_zone_conditions.dto import (
    DilemmaZoneInput,
    DilemmaZoneResult,
)
from dilemma_zone.application.ports.imu.dto import ImuSample
from dilemma_zone.application.ports.model_inference.dto import ModelInput, SignalDetection
from dilemma_zone.application.ports.speed.dto import CenterFrameSpeed
from dilemma_zone.application.state_store import DrivingStateStore
from dilemma_zone.application.use_cases.collect_hardware import CollectHardwareService
from dilemma_zone.application.use_cases.decide_dilemma_zone import (
    DilemmaZoneDecisionService,
)
from dilemma_zone.application.use_cases.deliver_notification import (
    DeliverNotificationService,
)
from dilemma_zone.application.use_cases.infer_models import InferModelsService
from dilemma_zone.application.use_cases.output_driving_state import (
    OutputDrivingStateService,
)
from dilemma_zone.domain.notification_policy import NotificationPolicy
from dilemma_zone.domain.values import (
    Judgement,
    NotificationIntent,
    classify_conditions,
)
from dilemma_zone.settings import SignalTargetSettings


def present[T](value: T | None) -> T:
    assert value is not None
    return value


class NotificationPolicyTests(unittest.TestCase):
    def test_prd_four_combinations_and_unknown(self) -> None:
        for stop, go, judgement, intent in (
            (True, False, Judgement.STOP_ONLY, NotificationIntent.WARNING),
            (False, True, Judgement.PASS_ONLY, NotificationIntent.CLEAR),
            (True, True, Judgement.BOTH, NotificationIntent.CLEAR),
            (False, False, Judgement.NEITHER, NotificationIntent.WARNING),
            (None, None, Judgement.UNDETERMINED, NotificationIntent.UNDETERMINED),
        ):
            with self.subTest(stop=stop, go=go):
                self.assertEqual(classify_conditions(stop, go), judgement)
                self.assertEqual(NotificationPolicy().decide(judgement), intent)

    def test_partial_result_does_not_silently_become_false(self) -> None:
        with self.assertRaises(ValueError):
            classify_conditions(None, False)


class ApplicationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.clock = ManualClock(TimePoint(clock_id="test-clock", ns=2_000_000_000))
        self.sources = ReplayObservations(synthetic_observations(self.clock.now()))
        self.store = DrivingStateStore("test-session")
        self.evidence = MemoryEvidence()
        self.notifications = MemoryNotifications()
        self.display = MemoryOutput()
        self.algorithm = InjectedConditionCalculator(True, False)
        self.validation = ValidationPolicy(
            max_age_ns=5_000_000_000,
            max_skew_ns=500_000_000,
            recovery_window_ns=1_000_000_000,
            require_arrival_time=True,
            require_acceleration=False,
        )
        self.parameters = DilemmaParameters(
            version="test-settings-v1",
            source="synthetic test fixture",
            reaction_time_s=1.0,
            time_margin_s=0.2,
            distance_margin_m=1.0,
        )
        self.deceleration_policy = DecelerationPolicy(
            version="test-deceleration-v1",
            source="synthetic test fixture",
            applicability="synthetic scenario only",
            deceleration_mps2=3.0,
        )
        self.policy_reader = FixedDecelerationAdapter(self.deceleration_policy)
        self.models = injected_models(self.sources)
        self.camera = SyntheticCamera(self.clock, "test-session")
        self.imu = SyntheticImu(self.clock, "test-session")

        def captured_at() -> TimePoint:
            sample = self.sources.current.signal or self.sources.current.direction
            return (
                (sample.meta.aligned_at or sample.meta.source_at)
                if sample
                else self.clock.now()
            )

        self.camera.captured_at = captured_at
        self.imu.captured_at = captured_at
        self.buffer = InferenceInputBuffer(
            session_id="test-session",
            clock_id=self.clock.now().clock_id,
            model_ids=tuple(self.models),
            max_frames=8,
            max_imu_samples=64,
            max_in_flight=2,
            imu_window_ns=100_000_000,
        )
        self.collector = CollectHardwareService(
            state_store=self.store,
            inference_input_buffer=self.buffer,
            app_clock=self.clock,
            camera_reader=self.camera,
            imu_reader=self.imu,
            vehicle_speed_reader=self.sources,
            evidence_recorder=self.evidence,
        )
        self.inferencer = InferModelsService(
            store=self.store,
            inference_input_buffer=self.buffer,
            clock=self.clock,
            models=self.models,
            evidence=self.evidence,
        )
        self.decider = DilemmaZoneDecisionService(
            store=self.store,
            clock=self.clock,
            algorithm=self.algorithm,
            deceleration_value_reader=self.policy_reader,
            notification_policy=NotificationPolicy(),
            validation=self.validation,
            parameters=self.parameters,
            evidence=self.evidence,
        )
        self.notifier = DeliverNotificationService(
            store=self.store,
            clock=self.clock,
            notification=self.notifications,
            policy=DeliveryPolicy(repeat_interval_ns=None),
            evidence=self.evidence,
        )
        self.output = OutputDrivingStateService(
            store=self.store,
            clock=self.clock,
            output=self.display,
            evidence=self.evidence,
        )

    def collect(self) -> DrivingState:
        self.collector.collect()
        return self.inferencer.infer()

    def decide(self) -> Judgement:
        self.collect()
        return present(self.decider.decide().decision).judgement

    def codes(self) -> set[str]:
        return {issue.code for issue in present(self.store.snapshot().decision).issues}

    def test_hmm_preserves_yellow_decision_and_original_deadline_through_noise(self) -> None:
        tracker = SignalTargetTracker(SignalTargetSettings(), replay_yellow_duration_s=3)
        self.camera.captured_at = self.clock.now
        decisions = []
        colors = ("green", "green", "yellow", "yellow", "yellow", "green", "yellow", "red", "red")
        for n, color in enumerate(colors, 1):
            self.clock.advance(100_000_000)
            frame = self.camera.read_frames()[0]
            meta = replace(frame.meta, origin="replay")
            request = ModelInput(sequence=n, frame=replace(frame, meta=meta), imu_samples=())
            observed = tracker.observe(request, (
                SignalDetection(label=color, score=0.9, box_xyxy=(0.8, 0.65, 1.2, 0.85)),
            ))
            context = present(present(observed.direction).value)
            line = replace(meta, target_id=context.stop_line_id)
            motion = MotionObservations(distance=Observation(value=30., meta=line),
                                        arrival_time=Observation(value=2., meta=line))
            self.store.publish_speed(Observation(value=10., meta=meta))
            self.store.publish_perception(replace(observed, motion=motion), (), n, ())
            decisions.append(present(self.decider.decide().decision))
        for i, decision in enumerate(decisions[3:7]):
            self.assertEqual(decision.judgement, Judgement.STOP_ONLY)
            self.assertEqual(decision.yellow_event_id, "S1:frame-3")
            self.assertAlmostEqual(present(decision.request).yellow_remaining_s, 2.9 - i * 0.1)
        self.assertEqual(decisions[-1].judgement, Judgement.OUT_OF_SCOPE)
        self.assertIsNone(decisions[-1].yellow_event_id)

    def test_deceleration_policy_is_queried_once_and_preserved_in_evidence(
        self,
    ) -> None:
        reader = Mock(wraps=self.policy_reader)
        self.decider.deceleration_value_reader = reader
        self.assertEqual(self.decide(), Judgement.STOP_ONLY)
        reader.read_deceleration_value.assert_called_once_with(self.sources.current.context)
        decision = present(self.store.snapshot().decision)
        request = present(decision.request)
        self.assertIs(request.deceleration_policy, self.deceleration_policy)
        self.assertEqual(
            present(decision.result).deceleration_policy_version,
            self.deceleration_policy.version,
        )
        self.assertEqual(self.evidence.records[-1].decision, decision)
        self.notifier.deliver()
        self.output.output()
        self.assertEqual(self.notifications.requests[-1].decision, decision)
        self.assertEqual(self.display.requests[-1].current_decision, decision)

    def test_policy_failure_replaces_previous_decision_without_calling_algorithm(
        self,
    ) -> None:
        self.decide()
        reader = Mock()
        reader.read_deceleration_value.side_effect = OSError("policy unavailable")
        self.decider.deceleration_value_reader = reader
        decision = present(self.decider.decide().decision)
        self.assertEqual(decision.judgement, Judgement.UNDETERMINED)
        self.assertIn("deceleration_policy_failed", self.codes())
        self.assertEqual(len(self.algorithm.calls), 1)
        self.assertIsNone(decision.request)
        self.assertIsNone(decision.result)
        self.notifier.deliver()
        self.assertEqual(
            self.notifications.requests[-1].intent, NotificationIntent.UNDETERMINED
        )

    def test_invalid_policy_response_is_not_used_as_a_default(self) -> None:
        for response in (None, 3.0):
            with self.subTest(response=response):
                reader = Mock()
                reader.read_deceleration_value.return_value = response
                self.decider.deceleration_value_reader = reader
                self.assertEqual(self.decide(), Judgement.UNDETERMINED)
                self.assertIn("deceleration_policy_failed", self.codes())
                self.assertEqual(self.algorithm.calls, [])

    def test_invalid_inputs_and_out_of_scope_skip_policy_lookup(self) -> None:
        original = self.sources.current
        signal = present(original.signal)
        distance = present(original.motion.distance)
        cases = (
            replace(original, motion=replace(original.motion, distance=None)),
            replace(
                original,
                signal=replace(
                    signal,
                    value=replace(present(signal.value), color=SignalColor.GREEN),
                ),
            ),
            replace(
                original,
                motion=replace(original.motion, distance=replace(distance, value=0.0)),
            ),
        )
        reader = Mock()
        self.decider.deceleration_value_reader = reader
        for observations, expected in zip(
            cases,
            (Judgement.UNDETERMINED, Judgement.OUT_OF_SCOPE, Judgement.OUT_OF_SCOPE),
            strict=True,
        ):
            with self.subTest(expected=expected):
                self.sources.current = observations
                self.assertEqual(self.decide(), expected)
        reader.read_deceleration_value.assert_not_called()
        self.assertEqual(self.algorithm.calls, [])

    def test_each_calculation_uses_one_policy_snapshot_and_keeps_previous_evidence(
        self,
    ) -> None:
        second = replace(
            self.deceleration_policy,
            version="test-deceleration-v2",
            deceleration_mps2=2.0,
        )
        reader = Mock()
        reader.read_deceleration_value.side_effect = [self.deceleration_policy, second]
        self.decider.deceleration_value_reader = reader
        self.decide()
        before = present(self.store.snapshot().decision)
        self.decider.decide()
        after = present(self.store.snapshot().decision)
        self.assertEqual(reader.read_deceleration_value.call_count, 2)
        self.assertIs(
            present(before.request).deceleration_policy, self.deceleration_policy
        )
        self.assertIs(present(after.request).deceleration_policy, second)
        self.assertEqual(
            present(after.result).deceleration_policy_version, second.version
        )
        self.assertEqual(before.observation_version, after.observation_version)
        self.assertIn(before, [record.decision for record in self.evidence.records])

    def test_algorithm_result_with_another_policy_version_is_rejected(self) -> None:
        calculate = self.algorithm.calculate
        with patch.object(
            self.algorithm,
            "calculate",
            side_effect=lambda request: replace(
                calculate(request), deceleration_policy_version="different-policy"
            ),
        ):
            self.assertEqual(self.decide(), Judgement.UNDETERMINED)
        self.assertIn("algorithm_failed", self.codes())
        self.assertIsNone(present(self.store.snapshot().decision).result)
        self.assertEqual(
            present(
                present(self.store.snapshot().decision).request
            ).deceleration_policy,
            self.deceleration_policy,
        )

    def test_external_calculation_can_use_the_supplied_deceleration(self) -> None:
        calculate = self.algorithm.calculate

        def kinematic(request: DilemmaZoneInput) -> DilemmaZoneResult:
            stopping_distance = (
                request.speed_mps * request.parameters.reaction_time_s
                + request.speed_mps**2
                / (2 * request.deceleration_policy.deceleration_mps2)
                + request.parameters.distance_margin_m
            )
            return replace(
                calculate(request),
                can_stop=request.distance_m >= stopping_distance,
                can_pass=True,
            )

        with patch.object(self.algorithm, "calculate", side_effect=kinematic):
            self.assertEqual(self.decide(), Judgement.BOTH)
            lower = replace(
                self.deceleration_policy,
                version="lower-deceleration-v1",
                deceleration_mps2=2.0,
            )
            self.decider.deceleration_value_reader = FixedDecelerationAdapter(
                lower
            )
            self.assertEqual(
                present(self.decider.decide().decision).judgement, Judgement.PASS_ONLY
            )

    def test_collection_does_not_calculate_conditions_or_decide_notifications(
        self,
    ) -> None:
        state = self.collector.collect()
        self.assertEqual(self.algorithm.calls, [])
        self.assertIsNone(state.decision)
        self.assertEqual(state.decision_version, 0)
        self.assertEqual(state.speed, self.sources.current.speed)
        self.assertEqual(state.perception.results, ())
        self.assertTrue(all(not model.calls for model in self.models.values()))
        state = self.inferencer.infer()
        self.assertEqual(state.observations, self.sources.current)
        self.assertEqual(self.algorithm.calls, [])

    def test_failed_model_blocks_decision_without_reusing_previous_outputs(
        self,
    ) -> None:
        self.decide()

        def fail(model_input: ModelInput) -> None:
            raise OSError("inference failed")

        self.models["model-1"].on_infer = fail
        self.assertEqual(self.decide(), Judgement.UNDETERMINED)
        self.assertIn("model_failed", self.codes())
        self.assertIsNone(self.store.snapshot().perception.observations.signal)
        self.assertEqual(self.buffer.snapshot().frame_sequences, ())
        self.assertEqual(len(self.algorithm.calls), 1)

    def test_raw_frame_arrival_keeps_decision_but_new_model_results_invalidate_it(
        self,
    ) -> None:
        self.decide()
        decided = self.store.snapshot()
        self.assertIsNotNone(decided.current_decision(self.clock.now()))
        self.assertEqual(len(decided.frame_results), 2)
        buffered = self.collector.collect()
        self.assertIsNot(buffered.latest_frame, decided.latest_frame)
        self.assertEqual(buffered.frame_sequence, decided.frame_sequence + 1)
        self.assertIs(buffered.perception, decided.perception)
        self.assertEqual(buffered.frame_results, ())
        self.assertEqual(buffered.observation_version, decided.observation_version)
        self.assertIsNotNone(buffered.current_decision(self.clock.now()))
        inferred = self.inferencer.infer()
        self.assertGreater(inferred.observation_version, decided.observation_version)
        self.assertIsNone(inferred.current_decision(self.clock.now()))

    def test_runtime_delivers_and_outputs_the_collected_decision(self) -> None:
        runtime = DrivingRuntime(
            store=self.store,
            max_in_flight=self.buffer.max_in_flight,
            collector=self.collector,
            inferencer=self.inferencer,
            decider=self.decider,
            notifier=self.notifier,
            output=self.output,
        )
        runtime.run_once()

        state = self.store.snapshot()
        decision = present(state.current_decision(self.clock.now()))
        self.assertEqual(decision.judgement, Judgement.STOP_ONLY)
        self.assertEqual(self.notifications.requests[-1].decision, decision)
        self.assertEqual(self.display.requests[-1].current_decision, decision)
        self.assertTrue(present(state.notification_delivery).success)
        self.assertTrue(present(state.output_delivery).success)
        self.assertEqual(
            [record.operation for record in self.evidence.records],
            ["collect", "infer", "decide", "notify", "output"],
        )

    def test_all_four_conditions_pass_through_external_port_and_internal_policy(
        self,
    ) -> None:
        """정지·통과 조건의 네 가지 조합에서 판정과 알림이 각각 정책에 맞는지 확인한다(DZ-AT-01~04)."""
        self.collect()
        for stop, go, expected, intent in (
            (True, False, Judgement.STOP_ONLY, NotificationIntent.WARNING),
            (False, True, Judgement.PASS_ONLY, NotificationIntent.CLEAR),
            (True, True, Judgement.BOTH, NotificationIntent.CLEAR),
            (False, False, Judgement.NEITHER, NotificationIntent.WARNING),
        ):
            with self.subTest(stop=stop, go=go):
                self.algorithm.can_stop, self.algorithm.can_pass = stop, go
                state = self.decider.decide()
                decision = present(state.decision)
                self.assertEqual(decision.judgement, expected)
                self.assertEqual(decision.notification, intent)
                self.assertTrue(present(self.notifier.deliver()).success)
                self.assertEqual(self.notifications.requests[-1].intent, intent)
                self.output.output()
                self.assertEqual(
                    present(self.display.requests[-1].current_decision).judgement,
                    expected,
                )
                request = self.algorithm.calls[-1]
                self.assertEqual(request.observation_version, state.observation_version)
                self.assertEqual(request.yellow_remaining_s, 9.0)
                self.assertEqual(request.parameters, self.parameters)
                self.assertEqual(request.model_results, state.perception.results)
        self.assertEqual(len(self.algorithm.calls), 4)

    def test_partial_collection_preserves_original_sample_time(self) -> None:
        before = self.collect()
        self.clock.advance(100_000_000)
        speed = present(synthetic_observations(self.clock.now()).speed)
        self.sources.current = DrivingObservations(speed=speed)
        after = self.collector.collect()
        self.assertEqual(after.observation_version, before.observation_version + 1)
        self.assertEqual(after.observations.speed, speed)
        self.assertEqual(after.observations.signal, before.observations.signal)
        self.assertEqual(after.observations.motion, before.observations.motion)

    def test_explicit_missing_speed_is_not_zero_or_previous_speed(self) -> None:
        self.decide()
        self.sources.current = replace(
            self.sources.current,
            speed=replace(
                present(self.sources.current.speed),
                value=None,
                issues=(Issue(code="not_estimated", detail="speed unavailable"),),
            ),
        )
        self.assertEqual(self.decide(), Judgement.UNDETERMINED)
        self.assertIsNone(present(self.store.snapshot().observations.speed).value)
        self.assertIn("not_estimated", self.codes())
        self.assertEqual(len(self.algorithm.calls), 1)

    def test_zero_speed_is_valid_and_reaches_algorithm(self) -> None:
        self.sources.current = replace(
            self.sources.current,
            speed=replace(present(self.sources.current.speed), value=0.0),
        )
        self.assertEqual(self.decide(), Judgement.STOP_ONLY)
        self.assertEqual(self.algorithm.calls[-1].speed_mps, 0.0)

    def test_collection_failure_clears_failed_input_and_records_reason(self) -> None:
        class FailingSpeed:
            def read_speed(self) -> Observation[float] | None:
                raise OSError("test sensor unavailable")

        self.decide()
        self.collector.vehicle_speed_reader = FailingSpeed()
        self.assertEqual(self.decide(), Judgement.UNDETERMINED)
        state = self.store.snapshot()
        self.assertIsNone(state.observations.speed)
        self.assertIn("collection_failed", {i.code for i in state.hardware.issues})

    def test_invalid_numeric_inputs_do_not_reach_algorithm(self) -> None:
        original = self.sources.current
        speed = present(original.speed)
        for value in (-1.0, float("nan"), float("inf")):
            with self.subTest(value=value):
                self.sources.current = replace(
                    original, speed=replace(speed, value=value)
                )
                self.assertEqual(self.decide(), Judgement.UNDETERMINED)
                self.assertIn("invalid_value", self.codes())
        self.assertEqual(self.algorithm.calls, [])

    def test_optional_invalid_acceleration_is_omitted(self) -> None:
        motion = self.sources.current.motion
        acceleration = present(motion.acceleration)
        at = replace(
            self.clock.now(), ns=self.clock.now().ns - self.validation.max_skew_ns - 1
        )
        acceleration = replace(
            acceleration,
            value=float("nan"),
            meta=replace(acceleration.meta, source_at=at, aligned_at=at),
        )
        self.sources.current = replace(
            self.sources.current, motion=replace(motion, acceleration=acceleration)
        )
        self.assertEqual(self.decide(), Judgement.STOP_ONLY)
        self.assertIsNone(self.algorithm.calls[-1].acceleration_mps2)

    def test_vehicle_acceleration_does_not_require_stop_line_target(self) -> None:
        motion = self.sources.current.motion
        acceleration = present(motion.acceleration)
        acceleration = replace(
            acceleration, meta=replace(acceleration.meta, target_id=None)
        )
        self.sources.current = replace(
            self.sources.current, motion=replace(motion, acceleration=acceleration)
        )
        self.assertEqual(self.decide(), Judgement.STOP_ONLY)
        self.assertEqual(self.algorithm.calls[-1].acceleration_mps2, 0.0)

    def test_wrong_vehicle_signal_is_excluded(self) -> None:
        """다른 진입로의 신호를 받으면 계산을 건너뛰고 판단불가 사유를 남긴다(DZ-AT-05)."""
        observation = present(self.sources.current.signal)
        signal = replace(
            present(observation.value), approach_id="other-vehicle-approach"
        )
        self.sources.current = replace(
            self.sources.current, signal=replace(observation, value=signal)
        )
        self.assertEqual(self.decide(), Judgement.UNDETERMINED)
        self.assertIn("target_mismatch", self.codes())
        self.assertEqual(self.algorithm.calls, [])

    def test_unknown_direction_is_not_assumed_straight(self) -> None:
        """진행 방향을 알 수 없으면 계산을 건너뛰고 판단불가로 처리한다(DZ-AT-06)."""
        direction = present(self.sources.current.direction)
        self.sources.current = replace(
            self.sources.current,
            direction=replace(
                direction,
                value=replace(present(direction.value), movement=Movement.UNKNOWN),
            ),
        )
        self.assertEqual(self.decide(), Judgement.UNDETERMINED)
        self.assertIn("unknown_context", self.codes())
        self.assertEqual(self.algorithm.calls, [])

    def test_missing_distance_provides_reason(self) -> None:
        """정지선까지의 거리가 없으면 누락 사유를 남기고 판단불가 알림을 보낸다(DZ-AT-07)."""
        self.sources.current = replace(
            self.sources.current,
            motion=replace(self.sources.current.motion, distance=None),
        )
        self.assertEqual(self.decide(), Judgement.UNDETERMINED)
        self.assertIn("missing_input", self.codes())
        self.notifier.deliver()
        self.assertEqual(
            self.notifications.requests[-1].intent, NotificationIntent.UNDETERMINED
        )
        self.assertEqual(self.algorithm.calls, [])

    def test_expiration_and_skew_boundaries(self) -> None:
        """관측은 만료 시각까지 유효하며 1나노초 뒤에는 만료된다(DZ-AT-08)."""
        self.collect()
        self.clock.advance(self.validation.max_age_ns)
        self.assertEqual(
            present(self.decider.decide().decision).judgement, Judgement.STOP_ONLY
        )
        self.clock.advance(1)
        self.assertEqual(
            present(self.decider.decide().decision).judgement,
            Judgement.UNDETERMINED,
        )
        self.assertIn("expired_input", self.codes())

    def test_time_skew_prevents_algorithm_call(self) -> None:
        speed = present(self.sources.current.speed)
        at = replace(
            self.clock.now(), ns=self.clock.now().ns - self.validation.max_skew_ns - 1
        )
        self.sources.current = replace(
            self.sources.current,
            speed=replace(speed, meta=replace(speed.meta, aligned_at=at, source_at=at)),
        )
        self.assertEqual(self.decide(), Judgement.UNDETERMINED)
        self.assertIn("time_skew", self.codes())
        self.assertEqual(self.algorithm.calls, [])
        decision = present(self.store.snapshot().decision)
        diag = present(decision.diagnostics)
        self.assertIsNone(decision.request)
        self.assertTrue(diag.calculation_inputs_checked)
        self.assertEqual(present(diag.skew).ns, self.validation.max_skew_ns + 1)
        self.assertIs(diag.observations.speed, self.sources.current.speed)
        self.sources.current = replace(self.sources.current, speed=speed)
        self.collector.collect()
        self.assertIs(self.store.snapshot().speed, speed)
        self.assertEqual(present(diag.observations.speed).meta.source_at, at)

    def test_speed_specific_skew_limit_includes_boundary_and_preserves_other_inputs(self):
        self.decider.validation = replace(self.validation, max_speed_skew_ns=2_000_000_000)
        self.clock.advance(3_000_000_000)
        for lag, expected in (
            (2_000_000_000, Judgement.STOP_ONLY),
            (2_000_000_001, Judgement.UNDETERMINED),
        ):
            self.clock.advance(1)
            now = self.clock.now()
            obs = synthetic_observations(now)
            speed = present(obs.speed)
            at = replace(now, ns=now.ns - lag)
            self.sources.current = replace(
                obs, speed=replace(speed, meta=replace(speed.meta, aligned_at=at, source_at=at))
            )
            self.assertEqual(self.decide(), expected)
            skew = present(present(present(self.store.snapshot().decision).diagnostics).skew)
            self.assertEqual((skew.ns, skew.limit_ns), (lag, 2_000_000_000))
        self.clock.advance(1_000_000_000)
        now = self.clock.now()
        obs = synthetic_observations(now)
        signal = present(obs.signal)
        old = replace(now, ns=now.ns - 500_000_001)
        self.sources.current = replace(
            obs, signal=replace(signal, meta=replace(signal.meta, source_at=old, aligned_at=old))
        )
        self.assertEqual(self.decide(), Judgement.UNDETERMINED)
        self.assertIn("time_skew", self.codes())

    def test_model_input_time_is_checked_even_when_result_observations_are_fresh(
        self,
    ) -> None:
        old = self.clock.now()
        self.clock.advance(self.validation.max_age_ns + 1)
        self.sources.current = synthetic_observations(self.clock.now())
        self.camera.captured_at = lambda: old
        self.imu.captured_at = lambda: old
        self.assertEqual(self.decide(), Judgement.UNDETERMINED)
        self.assertIn("expired_input", self.codes())
        self.assertEqual(self.algorithm.calls, [])

    def test_center_frame_speed_accepts_only_the_known_lag_and_keeps_its_timestamp(self) -> None:
        self.clock.advance(6_000_000_000)
        now = self.clock.now()
        obs = synthetic_observations(now)
        at = replace(now, ns=now.ns - 3_500_000_000)
        meta = replace(present(obs.speed).meta, source_at=at, aligned_at=at)
        speed = CenterFrameSpeed(value=8.0, meta=meta, lookahead_ns=3_000_000_000)
        self.sources.current = replace(obs, speed=speed)
        self.assertEqual(self.decide(), Judgement.STOP_ONLY)
        decision = present(self.store.snapshot().decision)
        self.assertIs(present(decision.request).observations.speed, speed)
        skew = present(present(decision.diagnostics).skew)
        self.assertEqual((skew.ns, skew.limit_ns), (3_500_000_000, 3_500_000_000))
        self.assertLessEqual(
            decision.valid_until.ns, at.ns + self.validation.max_age_ns
        )

        self.clock.advance(1)
        self.sources.current = replace(
            synthetic_observations(self.clock.now()), speed=speed
        )
        self.assertEqual(self.decide(), Judgement.UNDETERMINED)
        self.assertIn("time_skew", self.codes())
        self.assertEqual(len(self.algorithm.calls), 1)

    def test_center_frame_speed_does_not_extend_other_inputs_skew_or_freshness(
        self,
    ) -> None:
        self.clock.advance(6_000_000_000)
        now = self.clock.now()
        obs = synthetic_observations(now)
        at = replace(now, ns=now.ns - 3_033_333_333)
        meta = replace(present(obs.speed).meta, source_at=at, aligned_at=at)
        speed = CenterFrameSpeed(value=8.0, meta=meta, lookahead_ns=3_000_000_000)
        signal = present(obs.signal)
        old_signal = replace(now, ns=now.ns - 600_000_000)
        self.sources.current = replace(
            obs,
            speed=speed,
            signal=replace(
                signal,
                meta=replace(signal.meta, source_at=old_signal, aligned_at=old_signal),
            ),
        )
        self.assertEqual(self.decide(), Judgement.UNDETERMINED)
        skew = present(
            present(present(self.store.snapshot().decision).diagnostics).skew
        )
        self.assertEqual((skew.ns, skew.limit_ns), (600_000_000, 500_000_000))
        self.clock.advance(2_000_000_000)
        self.sources.current = replace(
            synthetic_observations(self.clock.now()), speed=speed
        )
        self.assertEqual(self.decide(), Judgement.UNDETERMINED)
        self.assertIn("expired_input", self.codes())
        self.assertFalse(self.algorithm.calls)

    def test_skew_includes_frame_time_not_just_normalized_model_fields(self) -> None:
        old = replace(
            self.clock.now(), ns=self.clock.now().ns - self.validation.max_skew_ns - 1
        )
        self.camera.captured_at = lambda: old
        self.imu.captured_at = lambda: old
        self.assertEqual(self.decide(), Judgement.UNDETERMINED)
        self.assertIn("time_skew", self.codes())
        self.assertEqual(self.algorithm.calls, [])

    def test_unmapped_clock_and_future_samples_are_rejected(self) -> None:
        original = self.sources.current
        speed = present(original.speed)
        for at, code in (
            (TimePoint(clock_id="another-clock", ns=2_000_000_000), "clock_mismatch"),
            (replace(self.clock.now(), ns=self.clock.now().ns + 1), "future_input"),
        ):
            with self.subTest(code=code):
                self.sources.current = replace(
                    original,
                    speed=replace(speed, meta=replace(speed.meta, aligned_at=at)),
                )
                self.assertEqual(self.decide(), Judgement.UNDETERMINED)
                self.assertIn(code, self.codes())

    def test_out_of_order_sample_does_not_rewind_observations(self) -> None:
        before = self.collect()
        old = present(before.observations.speed)
        earlier = replace(old.meta.source_at, ns=old.meta.source_at.ns - 1)
        self.sources.current = replace(
            self.sources.current,
            speed=replace(
                old,
                value=99.0,
                meta=replace(old.meta, source_at=earlier, aligned_at=earlier),
            ),
        )
        after = self.collector.collect()
        self.assertEqual(after.observations.speed, old)
        self.assertEqual(after.observation_version, before.observation_version)
        self.assertIn("out_of_order", {issue.code for issue in after.hardware.issues})

    def test_foreign_session_input_is_rejected(self) -> None:
        speed = present(self.sources.current.speed)
        self.sources.current = replace(
            self.sources.current,
            speed=replace(speed, meta=replace(speed.meta, session_id="other-session")),
        )
        self.assertEqual(self.decide(), Judgement.UNDETERMINED)
        self.assertIsNone(self.store.snapshot().observations.speed)

    def test_repeated_observations_do_not_repeat_successful_warning(self) -> None:
        """같은 관측으로 다시 판정해도 직전에 전달한 경고를 반복하지 않는다(DZ-AT-09)."""

        class NoNewInputs:
            def read_frames(self) -> tuple[CameraFrame, ...]:
                return ()

            def read_samples(self) -> tuple[ImuSample, ...]:
                return ()

        self.decide()
        self.notifier.deliver()
        before = self.store.snapshot()
        self.collector.camera_reader = NoNewInputs()
        self.collector.imu_reader = NoNewInputs()
        self.decide()
        self.assertIsNone(self.notifier.deliver())
        self.assertEqual(
            self.store.snapshot().observation_version, before.observation_version
        )
        self.assertGreater(
            self.store.snapshot().decision_version, before.decision_version
        )
        self.assertEqual(len(self.notifications.delivered), 1)

    def test_repeated_warning_uses_injected_interval(self) -> None:
        self.notifier.policy = DeliveryPolicy(repeat_interval_ns=100_000_000)
        self.decide()
        self.notifier.deliver()
        self.clock.advance(99_999_999)
        self.assertIsNone(self.notifier.deliver())
        self.clock.advance(1)
        self.assertTrue(present(self.notifier.deliver()).success)
        self.assertEqual(len(self.notifications.delivered), 2)

    def test_warning_state_changes_are_delivered(self) -> None:
        self.decide()
        self.notifier.deliver()
        self.algorithm.can_stop, self.algorithm.can_pass = False, True
        self.decider.decide()
        self.notifier.deliver()
        self.assertEqual(
            [r.intent for r in self.notifications.requests],
            [NotificationIntent.WARNING, NotificationIntent.CLEAR],
        )

    def test_first_yellow_releases_only_after_all_tracked_lights_disappear_for_one_second(
        self,
    ):
        from dilemma_zone.application.ports.model_inference.dto import (
            LightTracks,
            TrafficResult,
        )

        self.assertEqual(self.decide(), Judgement.STOP_ONLY)
        obs = self.store.snapshot().perception.observations

        def detect(sequence, ns, visible, *, failed=False):
            at = TimePoint(clock_id="video", ns=ns)
            result = TrafficResult(
                model_id="traffic",
                model_version="test",
                input_sequence=sequence,
                frame_id=f"frame-{sequence}",
                input_at=at,
                observations=obs,
                detections=(),
                light_tracks=LightTracks(at, frozenset(visible), frozenset(visible)),
            )
            self.store.publish_perception(
                obs, () if failed else (result,), sequence, ()
            )
            return present(self.store.snapshot().yellow_result).released

        self.assertIsNone(detect(2, 0, [1, 2]))
        self.assertIsNone(detect(3, 2_000_000_000, [2]))
        self.assertIsNone(detect(4, 2_100_000_000, [3]))
        self.assertIsNone(detect(5, 3_099_999_999, [3]))
        self.assertIsNone(detect(6, 3_100_000_000, [1, 3]))
        self.assertIsNone(detect(7, 4_000_000_000, [3]))
        self.assertIsNone(detect(8, 4_500_000_000, [], failed=True))
        self.assertIsNone(detect(9, 5_000_000_000, [3]))
        self.assertIsNone(detect(10, 5_999_999_999, [3]))
        self.assertEqual(detect(11, 6_000_000_000, [3]), "passed")
        self.decider.decide()
        self.assertEqual(
            present(self.store.snapshot().yellow_result).released, "passed"
        )

    def test_recovery_within_injected_window(self) -> None:
        """복구 기한의 마지막 시각에 누락된 관측이 돌아오면 판정을 재개한다(DZ-AT-10)."""
        original = self.sources.current
        self.sources.current = replace(
            original, motion=replace(original.motion, distance=None)
        )
        self.assertEqual(self.decide(), Judgement.UNDETERMINED)
        self.clock.advance(self.validation.recovery_window_ns)
        self.sources.current = original
        self.assertEqual(self.decide(), Judgement.STOP_ONLY)

    def test_recovery_window_uses_playhead_only_for_recorded_video(self):
        original = self.sources.current
        reference = self.camera.read_frames()[0]

        def decide_at(video_ns):
            self.collect()
            meta = replace(reference.meta, origin="replay",
                           source_at=TimePoint(clock_id="video:sample", ns=video_ns),
                           aligned_at=self.clock.now(), received_at=self.clock.now())
            self.store.publish_frame(replace(reference, meta=meta))
            return present(self.decider.decide().decision)

        self.sources.current = replace(original, motion=replace(original.motion, distance=None))
        self.assertEqual(decide_at(0).judgement, Judgement.UNDETERMINED)
        self.clock.advance(self.validation.recovery_window_ns + 100_000_000)
        self.sources.current = original
        recovered = decide_at(800_000_000)
        self.assertEqual(recovered.judgement, Judgement.STOP_ONLY)
        self.assertEqual(recovered.decided_at, self.clock.now())
        self.sources.current = replace(original, motion=replace(original.motion, distance=None))
        self.assertEqual(decide_at(900_000_000).judgement, Judgement.UNDETERMINED)
        self.sources.current = original
        self.assertEqual(decide_at(900_000_001 + self.validation.recovery_window_ns).judgement,
                         Judgement.UNDETERMINED)
        self.assertIn("recovery_window_exceeded", self.codes())

    def test_recovery_beyond_injected_window_stays_undetermined(self) -> None:
        original = self.sources.current
        self.sources.current = replace(
            original, motion=replace(original.motion, distance=None)
        )
        self.decide()
        self.clock.advance(self.validation.recovery_window_ns + 1)
        self.sources.current = original
        self.assertEqual(self.decide(), Judgement.UNDETERMINED)
        self.assertIn("recovery_window_exceeded", self.codes())

    def test_new_approach_invalidates_previous_decision(self) -> None:
        """진입로가 바뀌면 이전 판정은 효력을 잃고 판단불가 알림을 보낸다(DZ-AT-11)."""
        self.decide()
        self.notifier.deliver()
        direction = present(self.sources.current.direction)
        self.sources.current = replace(
            self.sources.current,
            direction=replace(
                direction,
                value=replace(present(direction.value), approach_id="next-approach"),
            ),
        )
        self.collect()
        self.output.output()
        self.assertIsNone(self.display.requests[-1].current_decision)
        self.notifier.deliver()
        self.assertEqual(
            self.notifications.requests[-1].intent, NotificationIntent.UNDETERMINED
        )
        self.assertEqual(
            present(self.decider.decide().decision).judgement,
            Judgement.UNDETERMINED,
        )
        self.assertIn("target_mismatch", self.codes())

    def test_red_transition_clears_previous_warning(self) -> None:
        self.decide()
        self.notifier.deliver()
        signal = present(self.sources.current.signal)
        self.sources.current = replace(
            self.sources.current,
            signal=replace(
                signal, value=replace(present(signal.value), color=SignalColor.RED)
            ),
        )
        self.assertEqual(self.decide(), Judgement.OUT_OF_SCOPE)
        diag = present(present(self.store.snapshot().decision).diagnostics)
        self.assertFalse(diag.calculation_inputs_checked)
        self.assertIsNone(diag.skew)
        self.assertEqual(diag.scope_exit, "non_yellow")
        self.notifier.deliver()
        self.assertEqual(
            self.notifications.requests[-1].intent, NotificationIntent.CLEAR
        )

    def test_yellow_end_caps_the_decision_validity(self) -> None:
        timing = present(self.sources.current.timing)
        self.sources.current = replace(
            self.sources.current,
            timing=replace(
                timing, value=replace(present(timing.value), yellow_duration_s=2.0)
            ),
        )
        self.assertEqual(self.decide(), Judgement.STOP_ONLY)
        state = self.store.snapshot()
        decision = present(state.decision)
        yellow_ends_at_ns = self.clock.now().ns + 1_000_000_000
        self.assertEqual(decision.valid_until.ns, yellow_ends_at_ns - 1)
        self.assertIsNotNone(
            state.current_decision(replace(self.clock.now(), ns=yellow_ends_at_ns - 1))
        )
        self.assertIsNone(
            state.current_decision(replace(self.clock.now(), ns=yellow_ends_at_ns))
        )

    def test_uncertain_yellow_start_subtracts_the_unobserved_interval(self) -> None:
        signal = present(self.sources.current.signal)
        self.sources.current = replace(self.sources.current, signal=replace(
            signal, value=replace(present(signal.value), yellow_start_uncertainty_ns=200_000_000)
        ))
        self.decide()
        request = present(present(self.store.snapshot().decision).request)
        self.assertAlmostEqual(request.yellow_remaining_s, 8.8)

    def test_yellow_end_boundary_prevents_condition_calculation(self) -> None:
        timing = present(self.sources.current.timing)
        self.sources.current = replace(
            self.sources.current,
            timing=replace(
                timing, value=replace(present(timing.value), yellow_duration_s=1.0)
            ),
        )
        self.assertEqual(self.decide(), Judgement.OUT_OF_SCOPE)
        self.assertEqual(self.algorithm.calls, [])
        self.assertIsNone(present(self.store.snapshot().decision).request)

    def test_unrepresentable_yellow_duration_prevents_condition_calculation(
        self,
    ) -> None:
        timing = present(self.sources.current.timing)
        self.sources.current = replace(
            self.sources.current,
            timing=replace(
                timing, value=replace(present(timing.value), yellow_duration_s=1e308)
            ),
        )
        self.assertEqual(self.decide(), Judgement.UNDETERMINED)
        self.assertIn("invalid_timing", self.codes())
        self.assertEqual(self.algorithm.calls, [])

    def test_new_complete_approach_can_warn_again(self) -> None:
        self.decide()
        self.notifier.deliver()
        original = self.sources.current
        direction = present(original.direction)
        context = replace(
            present(direction.value),
            approach_id="new-approach",
            signal_id="new-signal",
            stop_line_id="new-line",
        )
        signal = present(original.signal)
        timing = present(original.timing)
        distance = present(original.motion.distance)
        arrival = present(original.motion.arrival_time)
        self.sources.current = replace(
            original,
            direction=replace(direction, value=context),
            signal=replace(
                signal,
                value=replace(
                    present(signal.value),
                    approach_id="new-approach",
                    signal_id="new-signal",
                    yellow_event_id="new-yellow-event",
                ),
                meta=replace(signal.meta, target_id="new-signal"),
            ),
            timing=replace(
                timing,
                value=replace(present(timing.value), signal_id="new-signal"),
                meta=replace(timing.meta, target_id="new-signal"),
            ),
            motion=replace(
                original.motion,
                distance=replace(
                    distance, meta=replace(distance.meta, target_id="new-line")
                ),
                arrival_time=replace(
                    arrival, meta=replace(arrival.meta, target_id="new-line")
                ),
            ),
        )
        self.assertEqual(self.decide(), Judgement.STOP_ONLY)
        self.assertTrue(present(self.notifier.deliver()).success)
        self.assertEqual(len(self.notifications.delivered), 2)
        self.assertEqual(self.notifications.requests[-1].context, context)

    def test_initial_yellow_without_confirmed_transition_is_undetermined(self) -> None:
        signal = present(self.sources.current.signal)
        self.sources.current = replace(
            self.sources.current,
            signal=replace(
                signal, value=replace(present(signal.value), yellow_started_at=None)
            ),
        )
        self.assertEqual(self.decide(), Judgement.UNDETERMINED)
        self.assertIn("unconfirmed_yellow_start", self.codes())

    def test_input_stream_stop_is_detected_without_collection(self) -> None:
        self.decide()
        self.clock.advance(self.validation.max_age_ns + 1)
        self.assertEqual(
            present(self.decider.decide().decision).judgement,
            Judgement.UNDETERMINED,
        )
        self.assertIn("expired_input", self.codes())
        self.notifier.deliver()
        self.assertEqual(
            self.notifications.requests[-1].intent, NotificationIntent.UNDETERMINED
        )

    def test_algorithm_exception_does_not_become_false_conditions(self) -> None:
        def fail(request: DilemmaZoneInput) -> None:
            raise OSError("test algorithm failed")

        self.algorithm.on_calculate = fail
        self.assertEqual(self.decide(), Judgement.UNDETERMINED)
        self.assertIn("algorithm_failed", self.codes())

    def test_algorithm_unknown_result_keeps_its_reason(self) -> None:
        self.algorithm.can_stop, self.algorithm.can_pass = None, None
        self.assertEqual(self.decide(), Judgement.UNDETERMINED)
        self.assertIn("injected_unknown", self.codes())

    def test_algorithm_result_must_match_requested_version(self) -> None:
        class WrongVersion(InjectedConditionCalculator):
            def calculate(self, request: DilemmaZoneInput) -> DilemmaZoneResult:
                return replace(
                    super().calculate(request),
                    observation_version=request.observation_version + 1,
                )

        self.decider.algorithm = WrongVersion(True, False)
        self.assertEqual(self.decide(), Judgement.UNDETERMINED)
        self.assertIn("algorithm_failed", self.codes())

    def test_collection_during_algorithm_does_not_publish_old_result_as_current(
        self,
    ) -> None:
        self.collect()

        def collect_new(request: DilemmaZoneInput) -> None:
            speed = present(self.sources.current.speed)
            self.sources.current = replace(
                self.sources.current, speed=replace(speed, value=12.0)
            )
            self.collect()

        self.algorithm.on_calculate = collect_new
        state = self.decider.decide()
        self.assertIsNone(state.decision)
        record = self.evidence.records[-1]
        self.assertIn("superseded_decision", {i.code for i in record.issues})
        self.assertLess(
            present(record.decision).observation_version, state.observation_version
        )

    def test_notification_failure_retries_with_same_idempotency_key(self) -> None:
        self.decide()
        decision = self.store.snapshot().decision
        self.notifications.failures_remaining = 1
        first = present(self.notifier.deliver())
        self.assertFalse(first.success)
        second = present(self.notifier.deliver())
        self.assertTrue(second.success)
        self.assertEqual(first.delivery_key, second.delivery_key)
        self.assertEqual(self.store.snapshot().decision, decision)
        self.assertIsNone(self.notifier.deliver())

    def test_concurrent_notification_calls_only_deliver_once(self) -> None:
        self.decide()
        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(lambda _: self.notifier.deliver(), range(8)))
        self.assertEqual(sum(r is not None for r in results), 1)
        self.assertEqual(len(self.notifications.delivered), 1)

    def test_output_failure_is_separate_from_judgement_and_visible_next_time(
        self,
    ) -> None:
        self.decide()
        before = self.store.snapshot().decision
        self.display.fail = True
        self.assertFalse(self.output.output().success)
        self.assertEqual(self.store.snapshot().decision, before)
        self.display.fail = False
        self.assertTrue(self.output.output().success)
        self.assertFalse(
            present(self.display.requests[-1].snapshot.output_delivery).success
        )
        self.assertEqual(present(self.display.requests[-1].current_decision), before)

    def test_recording_failure_is_observable_and_does_not_prevent_notification(
        self,
    ) -> None:
        self.evidence.fail = True
        self.decide()
        self.assertEqual(
            present(self.store.snapshot().recording_issue).code, "recording_failed"
        )
        self.assertTrue(present(self.notifier.deliver()).success)
        self.evidence.fail = False
        self.output.output()
        self.assertIsNone(self.store.snapshot().recording_issue)

    def test_snapshots_are_immutable_and_do_not_change_after_publication(self) -> None:
        snapshot = self.collect()
        with self.assertRaises(FrozenInstanceError):
            snapshot.__setattr__("observation_version", 100)
        self.decider.decide()
        self.assertIsNone(snapshot.decision)
        self.assertIsNotNone(self.store.snapshot().decision)


if __name__ == "__main__":
    unittest.main()
