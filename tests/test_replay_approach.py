import unittest
from contextlib import ExitStack
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from simulation_fixtures import ManualClock, SyntheticCamera

from dilemma_zone.adapter_factory import build_adapters
from dilemma_zone.adapter_plugins import AdapterContext
from dilemma_zone.adapters.outbound.deceleration.fixed import FixedDecelerationAdapter
from dilemma_zone.adapters.outbound.dilemma_zone_conditions.kinematic import KinematicConditions
from dilemma_zone.adapters.outbound.evidence.none import DiscardEvidence
from dilemma_zone.adapters.outbound.model_inference.stopline._distance_filter import (
    StopLineDistanceFilter,
)
from dilemma_zone.adapters.outbound.model_inference.stopline._replay import road_observations
from dilemma_zone.adapters.outbound.model_inference.stopline.onnx import StopLineModelAdapter
from dilemma_zone.adapters.outbound.model_inference.traffic._target import (
    SignalTargetTracker,
)
from dilemma_zone.adapters.outbound.model_inference.traffic.onnx import SignalDetection
from dilemma_zone.application.observation_validation import yellow_elapsed_ns
from dilemma_zone.application.ports.camera.dto import DepthImage, RgbImage
from dilemma_zone.application.ports.common.dto import (
    MotionObservations,
    Observation,
    SignalColor,
    TimePoint,
)
from dilemma_zone.application.ports.model_inference.dto import ModelInput
from dilemma_zone.application.ports.speed.dto import CenterFrameSpeed
from dilemma_zone.application.state_store import DrivingStateStore
from dilemma_zone.application.use_cases.decide_dilemma_zone import DilemmaZoneDecisionService
from dilemma_zone.domain.notification_policy import NotificationPolicy
from dilemma_zone.domain.values import Judgement
from dilemma_zone.settings import ReplayApproach, SignalTargetSettings, read_settings

TARGET = SignalTargetSettings(signal_roi=(0.4, 0.3, 0.6, 0.5))
PROFILE = ReplayApproach(
    lane_x=(0.35, 0.65),
    horizon_y=0.5,
    height_times_focal_m_px=120,
    front_offset_m=1,
    yellow_duration_s=3,
    max_skew_ns=500_000_000,
)


def request(n: int, *, sequence: int | None = None) -> ModelInput:
    at = TimePoint(clock_id="app", ns=10_000_000_000 + n * 100_000_000)
    frame = SyntheticCamera(ManualClock(at), "session").read_frames()[0]
    frame = replace(
        frame,
        rgb=RgbImage(width=100, height=100, data=bytes(30_000), encoding="rgb8"),
        depth=DepthImage(width=100, height=100, data=bytes(20_000), scale_m=0.001),
        meta=replace(
            frame.meta,
            source_at=TimePoint(clock_id="video", ns=n * 100_000_000),
            record_id=f"frame-{n}",
            origin="replay",
            provider_id="video-file",
            configuration_id="evening-drive.mp4",
        ),
    )
    return ModelInput(
        sequence=n if sequence is None else sequence, frame=frame
    )


def detection(color: str, x: float = 50) -> SignalDetection:
    return SignalDetection(label=color, score=0.9, box_xyxy=(x - 5, 36, x + 5, 44))


class ReplayApproachTests(unittest.TestCase):
    def test_light_tracks_follow_raw_boxes_across_reordering_color_and_short_absence(
        self,
    ):
        tracker = SignalTargetTracker(TARGET)

        def read(n, *lights):
            req = request(n)
            tracker.observe(req, lights)
            tracks = tracker.light_tracks
            self.assertEqual(tracks.at, req.frame.meta.source_at)
            return tracks

        self.assertFalse(read(1, detection("green", 50), detection("red", 80)).visible)
        initial = read(2, detection("yellow", 79), detection("red", 51)).visible
        self.assertEqual(len(initial), 2)
        reordered = read(3, detection("green", 50), detection("green", 80))
        self.assertEqual(reordered.visible, initial)
        partial = read(4, detection("red", 50))
        self.assertEqual(len(partial.visible), 1)
        self.assertEqual(partial.active, initial)
        missed = read(5)
        self.assertFalse(missed.visible)
        self.assertEqual(missed.active, initial)
        self.assertEqual(read(12, detection("green", 80)).visible, initial - partial.visible)
        self.assertFalse(read(13, detection("red", 8)).visible)
        unrelated = read(14, detection("red", 8))
        self.assertTrue(unrelated.visible)
        self.assertTrue(unrelated.visible.isdisjoint(initial))
        self.assertTrue(read(23, detection("red", 8)).active.isdisjoint(initial))

    def test_unique_signal_context_confirmed_event_and_expiry(self) -> None:
        tracker = SignalTargetTracker(
            TARGET, replay_yellow_duration_s=PROFILE.yellow_duration_s
        )
        first = tracker.observe(request(1), (detection("green"), detection("red", 75)))
        assert (
            first.direction
            and first.direction.value
            and first.signal
            and first.signal.value
            and first.timing
            and first.timing.value
        )
        self.assertEqual(first.direction.value.approach_id, "evening-drive")
        self.assertEqual(first.direction.value.stop_line_id, "evening-drive-line")
        self.assertEqual(first.direction.value.signal_id, first.signal.value.signal_id)
        self.assertEqual(first.timing.value.yellow_duration_s, 3)
        self.assertEqual(first.timing.meta.provider_id, "clip-assumption")
        self.assertEqual(first.signal.meta.confidence, 0.9)
        second = tracker.observe(request(2), (detection("yellow"),))
        assert second.signal and second.signal.value
        yellow = second.signal.value
        self.assertEqual(yellow.yellow_started_at, request(2).frame.meta.source_at)
        self.assertIsNotNone(yellow.yellow_event_id)
        ambiguous = tracker.observe(
            request(4), (detection("yellow"), detection("green", 51))
        )
        assert ambiguous.signal and ambiguous.direction and ambiguous.direction.value
        self.assertIsNone(ambiguous.direction.value.signal_id)
        self.assertIsNone(ambiguous.signal.value)
        self.assertEqual(ambiguous.signal.issues[0].code, "ambiguous_signal")
        resumed = tracker.observe(request(5), (detection("yellow"),))
        assert resumed.signal and resumed.signal.value
        self.assertEqual(resumed.signal.value.yellow_event_id, yellow.yellow_event_id)
        slow = replace(
            resumed.signal,
            meta=replace(
                resumed.signal.meta,
                aligned_at=TimePoint(clock_id="app", ns=20_000_000_000),
            ),
        )
        self.assertEqual(
            yellow_elapsed_ns(slow, TimePoint(clock_id="app", ns=20_010_000_000)),
            310_000_000,
        )
        for n in range(6, 9):
            red = tracker.observe(request(n), (detection("red"),)).signal.value
            self.assertEqual(red.color, SignalColor.RED)
            self.assertIsNone(red.yellow_event_id)
        reset = tracker.observe(request(14), (detection("yellow"),))
        assert reset.signal and reset.signal.value
        self.assertNotEqual(reset.signal.value.signal_id, yellow.signal_id)
        self.assertEqual(reset.signal.value.yellow_started_at, request(14).frame.meta.source_at)

    def test_skipped_capture_bounds_onset_and_unsupported_labels_remain_unknown(
        self,
    ) -> None:
        tracker = SignalTargetTracker(
            TARGET, replay_yellow_duration_s=PROFILE.yellow_duration_s
        )
        tracker.observe(request(1), (detection("green"),))
        skipped = tracker.observe(request(3, sequence=2), (detection("yellow"),))
        assert skipped.signal and skipped.signal.value
        self.assertEqual(skipped.signal.value.color, SignalColor.YELLOW)
        self.assertEqual(skipped.signal.value.yellow_started_at, request(3).frame.meta.source_at)
        self.assertEqual(skipped.signal.value.yellow_start_uncertainty_ns, 200_000_000)
        held = tracker.observe(request(5), ())
        self.assertIs(held.signal, skipped.signal)
        self.assertIsNone(tracker.target_index)
        for n, detections, code in (
            (6, (detection("green arrow"),), "unsupported_signal"),
            (7, (), "signal_not_found"),
        ):
            result = tracker.observe(request(n), detections)
            assert result.signal
            self.assertEqual(result.signal.issues[0].code, code)
            self.assertIsNone(result.signal.value)

    def test_reacquires_small_moving_box_without_restarting_the_yellow_clock(self) -> None:
        tracker = SignalTargetTracker(TARGET, replay_yellow_duration_s=3)
        box = (43, 37, 57, 43)
        times = []
        for n, color in enumerate(("green", "yellow", "yellow", None, None, "yellow"), 1):
            # 다섯 픽셀 이동하면 높이 6px인 박스의 IoU가 0.2 아래로 떨어진다.
            xyxy = box if n < 6 else (45, 32, 59, 38)
            items = (replace(detection(color), box_xyxy=xyxy),) if color else ()
            obs = tracker.observe(request(n), items)
            if n >= 3:
                self.assertEqual(obs.signal.value.yellow_event_id, "S1:frame-2")
                self.assertEqual(obs.signal.value.yellow_started_at, request(2).frame.meta.source_at)
                times.append(obs.signal.meta.source_at.ns)
        self.assertEqual(times, [300_000_000, 300_000_000, 300_000_000, 600_000_000])
        # 두 후보가 가까우면 선택하지 않고, 유지 기한을 넘긴 뒤에는 처음 본 황색으로 취급한다.
        ambiguous = tracker.observe(request(7), (
            replace(detection("yellow"), box_xyxy=box),
            replace(detection("yellow"), box_xyxy=(44, 37, 58, 43)),
        ))
        self.assertEqual(ambiguous.signal.issues[0].code, "ambiguous_signal")
        self.assertIsNone(tracker.target_index)
        other = tracker.observe(request(11), (detection("yellow"),))
        self.assertEqual(other.signal.value.yellow_started_at, request(11).frame.meta.source_at)
        self.assertNotEqual(other.signal.value.signal_id, "S1")

    def test_first_yellow_is_immediate_and_reused_through_color_noise_until_deadline(self):
        tracker = SignalTargetTracker(TARGET)

        def read(n, color):
            hit = replace(detection(color), score=0.53)
            observation = tracker.observe(request(n), (hit,)).signal
            self.assertEqual(observation.value.color, color)
            self.assertEqual(observation.meta.confidence, hit.score)
            return observation.value

        first = read(1, "yellow")
        self.assertEqual(first.yellow_event_id, "S1:frame-1")
        self.assertEqual(first.yellow_started_at, request(1).frame.meta.source_at)
        self.assertIsNone(read(2, "red").yellow_event_id)
        self.assertEqual(read(3, "yellow"), first)
        self.assertIsNone(read(4, "green").yellow_started_at)
        self.assertEqual(read(5, "yellow"), first)
        for n in range(6, 29):
            self.assertIsNone(read(n, "red").yellow_event_id)
        self.assertEqual(read(29, "yellow"), first)
        self.assertIsNone(read(30, "green").yellow_event_id)
        new = read(31, "yellow")
        self.assertEqual(new.signal_id, first.signal_id)
        self.assertEqual(new.yellow_event_id, "S1:frame-31")
        self.assertEqual(new.yellow_started_at, request(31).frame.meta.source_at)

    def test_continuous_yellow_past_three_seconds_does_not_restart(self):
        tracker = SignalTargetTracker(TARGET)
        first = tracker.observe(request(1), (detection("yellow"),)).signal.value
        for n in range(2, 36):
            current = tracker.observe(request(n), (detection("yellow"),)).signal.value
            self.assertEqual(current, first)

    def test_reacquisition_grace_retains_identity_but_does_not_publish_stale_color(self) -> None:
        for reacquire, expected_event in ((True, "S1:frame-3"), (False, "S2:frame-14")):
            with self.subTest(reacquire=reacquire):
                tracker = SignalTargetTracker(TARGET, replay_yellow_duration_s=3)
                tracker.observe(request(1), (detection("green"),))
                tracker.observe(request(3), (detection("yellow"),))
                yellow = tracker.observe(request(4), (detection("yellow"),)).signal.value
                self.assertEqual(yellow.yellow_start_uncertainty_ns, 200_000_000)
                for n in range(5, 10):
                    missing = tracker.observe(request(n), ())
                self.assertIsNone(missing.signal.value)
                if not reacquire:
                    for n in range(10, 14):
                        tracker.observe(request(n), ())
                resumed = tracker.observe(request(10 if reacquire else 14), (detection("yellow"),))
                self.assertEqual(resumed.signal.value.yellow_event_id, expected_event)
                if reacquire:
                    self.assertEqual(resumed.signal.value.yellow_started_at, yellow.yellow_started_at)

    def test_legacy_hmm_keys_do_not_affect_tracking_settings(self):
        base = Path(__file__).with_name("fixtures").joinpath("simulation.toml").read_text()
        with TemporaryDirectory() as folder:
            path = Path(folder) / "config.toml"
            path.write_text(base + "\n[signal_target]\nsignal_hold_s=0.25\nhmm_memory_s=1.2\n"
                            "hmm_observation_accuracy=0.85\nhmm_switch_probability=0.76\n")
            settings = read_settings(path).signal_target
            self.assertEqual(settings, SignalTargetSettings(signal_hold_s=0.25))

    @unittest.skipUnless(find_spec("numpy"), "requires CPU model dependencies")
    def test_same_view_resized_preserves_stop_line_distance(self) -> None:
        req = request(1)
        for width, height, row in ((1920, 1080, 560), (1440, 810, 420)):
            with self.subTest(width=width, height=height):
                rgb = replace(req.frame.rgb, width=width, height=height, data=bytes(3 * width * height))
                depth = replace(req.frame.depth, width=width, height=height, data=bytes(2 * width * height))
                scaled = replace(req, frame=replace(req.frame, rgb=rgb, depth=depth))
                mask = bytearray(width * height)
                start = row * width
                mask[start:start + width] = bytes([1]) * width
                motion = road_observations(
                    scaled, bytes(mask), width, height, PROFILE, pixel_scale=height / 1080
                ).motion
                assert motion.distance
                self.assertEqual(motion.distance.value, 5.0)

    @unittest.skipUnless(find_spec("numpy"), "requires CPU model dependencies")
    def test_stop_line_distance_and_eta_require_lane_and_compatible_speed(self) -> None:
        req = request(32)
        speed = Observation(
            value=2.0, meta=replace(req.frame.meta, record_id="speed-9")
        )
        mask = bytearray(100 * 100)

        def band(row: int, category: int) -> None:
            mask[100 * row + 40 : 100 * row + 60] = bytes([category]) * 20

        def motion(s: Observation[float] | None = speed) -> MotionObservations:
            return road_observations(
                replace(req, speed=s), bytes(mask), 100, 100, PROFILE
            ).motion

        band(70, 2)
        distance = motion().distance
        assert distance
        self.assertIsNone(distance.value)
        self.assertEqual(distance.issues[0].code, "stop_line_not_found")
        band(70, 1)
        good = motion()
        assert good.distance and good.arrival_time
        self.assertEqual(good.distance.meta.target_id, "evening-drive-line")
        self.assertEqual(good.distance.value, 5)
        self.assertEqual(good.arrival_time.value, 2.5)
        self.assertEqual(good.distance.meta.target_id, good.arrival_time.meta.target_id)
        self.assertIn("speed-9", good.arrival_time.meta.record_id)
        old = replace(
            speed,
            meta=replace(speed.meta, source_at=replace(speed.meta.source_at, ns=0)),
        )
        for s, code in (
            (None, "missing_input"),
            (replace(speed, value=0.0), "vehicle_stopped"),
            (old, "arrival_time_skew"),
        ):
            eta = motion(s).arrival_time
            assert eta
            self.assertIsNone(eta.value)
            self.assertEqual(eta.issues[0].code, code)
        centered = CenterFrameSpeed(
            value=old.value, meta=old.meta, lookahead_ns=3_000_000_000
        )
        eta = motion(centered).arrival_time
        assert eta
        self.assertEqual(eta.value, 2.5)
        # Both source and app clocks must pass. The allowance only covers older speed.
        aligned = req.frame.meta.aligned_at
        assert aligned is not None
        for delta in (-3_500_000_001, 500_000_001):
            eta = motion(
                replace(
                    centered,
                    meta=replace(
                        centered.meta,
                        aligned_at=replace(aligned, ns=aligned.ns + delta),
                    ),
                )
            ).arrival_time
            assert eta
            self.assertIsNone(eta.value)
            self.assertEqual(eta.issues[0].code, "arrival_time_skew")
        band(90, 1)
        ambiguous = motion().distance
        assert ambiguous
        self.assertEqual(ambiguous.issues[0].code, "ambiguous_stop_line")

    def test_live_camera_tracks_target_and_times_the_transition_on_the_aligned_clock(
        self,
    ) -> None:
        tracker = SignalTargetTracker(TARGET)
        for n, color in enumerate(("green", "yellow", "yellow"), 1):
            req = request(n)
            meta = replace(
                req.frame.meta,
                origin="live",
                provider_id="board-camera",
                record_id=f"capture:{n}",
                configuration_id="mount-v1",
            )
            obs = tracker.observe(
                replace(req, frame=replace(req.frame, meta=meta)), (detection(color),)
            )
            assert (
                obs.direction
                and obs.direction.value
                and obs.signal
                and obs.signal.value
            )
            self.assertEqual(obs.direction.value.signal_id, "S1")
            self.assertEqual(obs.direction.value.approach_id, meta.session_id)
            self.assertEqual(obs.signal.meta.configuration_id, "mount-v1")
            self.assertIsNone(obs.timing)
        assert obs.signal and obs.signal.value
        self.assertEqual(obs.signal.value.yellow_started_at, request(2).frame.meta.aligned_at)
        self.assertIsNotNone(obs.signal.value.yellow_event_id)

    @unittest.skipUnless(find_spec("numpy"), "requires CPU model dependencies")
    def test_live_stop_line_and_yellow_timing_reach_stop_decision(self):
        settings = read_settings(Path(__file__).parent / "fixtures/simulation.toml")
        profile = replace(PROFILE, height_times_focal_m_px=520)
        tracker = SignalTargetTracker(TARGET, replay_yellow_duration_s=profile.yellow_duration_s)
        for n, color in enumerate(("green", "yellow", "yellow"), 1):
            req = request(n)
            frame = replace(req.frame, meta=replace(req.frame.meta, origin="live", provider_id="board-camera"))
            req = replace(req, frame=frame, speed=Observation(value=5.0, meta=frame.meta))
            traffic = tracker.observe(req, (detection(color),))
        mask = bytearray(10_000)
        mask[7040:7060] = bytes([1]) * 20
        processor = SimpleNamespace(frame_size=(100, 100), pixel_scale=1.0,
                                    mask_bytes=lambda _: bytes(mask))
        session = Mock()
        session.run.return_value = [None]
        session.get_inputs.return_value = [SimpleNamespace(name="images")]
        clock = ManualClock(frame.meta.received_at)
        with ExitStack() as stack, patch(
            "dilemma_zone.adapters.outbound.model_inference.stopline.onnx.load_bundle",
            return_value=(session, None, "fake-segmentation"),
        ):
            context = AdapterContext(clock=clock, session_id=frame.meta.session_id,
                                     config_dir=Path.cwd(), options={}, resources=stack,
                                     model_id="stopline", replay_approach=profile)
            calibrated = StopLineModelAdapter(context).infer_prepared(req, processor, None)
            unconfigured = StopLineModelAdapter(replace(context, replay_approach=None))
            self.assertIsNone(unconfigured.infer_prepared(req, processor, None).observations.motion.distance)
        motion = calibrated.observations.motion
        self.assertEqual(motion.distance.value, 25)
        self.assertEqual(motion.arrival_time.value, 5)
        self.assertEqual(motion.distance.meta.origin, "live")
        self.assertEqual(motion.distance.meta.provider_id, "flat-road-estimate")
        self.assertEqual(traffic.timing.meta.provider_id, "configured-yellow-duration")
        self.assertEqual(traffic.direction.value.stop_line_id, motion.distance.meta.target_id)

        store = DrivingStateStore(frame.meta.session_id)
        store.publish_frame(frame)
        store.publish_speed(req.speed)
        store.publish_perception(replace(traffic, motion=motion), (calibrated,), req.sequence, ())
        service = DilemmaZoneDecisionService(
            store=store, clock=clock, algorithm=KinematicConditions(),
            deceleration_value_reader=FixedDecelerationAdapter(),
            notification_policy=NotificationPolicy(), validation=settings.validation,
            parameters=settings.parameters, evidence=DiscardEvidence(),
        )
        state = service.decide()
        self.assertEqual(state.decision.judgement, Judgement.STOP, state.decision.issues)
        self.assertEqual(state.active_display_decision(clock.now()), state.decision)

    @unittest.skipUnless(find_spec("numpy"), "requires CPU model dependencies")
    def test_live_stop_line_predicts_briefly_and_uses_reacquired_measurement(self):
        settings = read_settings(Path(__file__).parent / "fixtures/simulation.toml")
        profile = replace(PROFILE, height_times_focal_m_px=520)
        tracker = SignalTargetTracker(TARGET, replay_yellow_duration_s=3)
        clock = ManualClock(request(1).frame.meta.received_at)
        session = Mock()
        session.run.return_value = [None]
        session.get_inputs.return_value = [SimpleNamespace(name="images")]
        with ExitStack() as stack, patch(
            "dilemma_zone.adapters.outbound.model_inference.stopline.onnx.load_bundle",
            return_value=(session, None, "test"),
        ):
            adapter = StopLineModelAdapter(AdapterContext(
                clock=clock, session_id="session", config_dir=Path.cwd(), options={},
                resources=stack, model_id="stopline", replay_approach=profile,
            ))

            def observe(n, color, row):
                req = request(n)
                meta = replace(req.frame.meta, origin="live", provider_id="board-camera")
                req = replace(
                    req, frame=replace(req.frame, meta=meta), speed=Observation(value=5.0, meta=meta)
                )
                mask = bytearray(10_000)
                if row is not None:
                    mask[row * 100 + 40:row * 100 + 60] = bytes([1]) * 20
                processor = SimpleNamespace(
                    frame_size=(100, 100), pixel_scale=1.0, mask_bytes=lambda _: bytes(mask),
                )
                traffic = tracker.observe(req, (detection(color),))
                return req, traffic, adapter.infer_prepared(req, processor, None)

            _, _, first = observe(1, "green", 70)
            self.assertEqual(first.observations.motion.distance.value, 25)
            _, _, first_miss = observe(2, "green", None)
            self.assertIsNone(first_miss.observations.motion.distance.value)
            _, _, measured = observe(3, "yellow", 72)
            req, traffic, missed = observe(4, "yellow", None)
            _, _, next_miss = observe(5, "yellow", None)
            _, _, reacquired = observe(6, "yellow", 73)
            _, _, missed_again = observe(7, "yellow", None)
            _, _, still_predicting = observe(16, "yellow", None)
            _, _, expired = observe(37, "yellow", None)

        motion = missed.observations.motion
        self.assertEqual(motion.distance.meta.provider_id, "stop-line-kalman-prediction")
        self.assertLess(motion.distance.value, measured.observations.motion.distance.value)
        self.assertLess(next_miss.observations.motion.distance.value, motion.distance.value)
        self.assertEqual(missed.mask, bytes(10_000))
        self.assertAlmostEqual(motion.arrival_time.value, motion.distance.value / 5)
        self.assertEqual(motion.arrival_time.meta.valid_until, motion.distance.meta.valid_until)
        self.assertEqual(reacquired.observations.motion.distance.value, 520 / 23 - 1)
        self.assertEqual(reacquired.observations.motion.distance.meta.provider_id, "flat-road-estimate")
        self.assertGreater(missed_again.observations.motion.distance.value, next_miss.observations.motion.distance.value)
        self.assertIsNotNone(still_predicting.observations.motion.distance.value)
        self.assertIsNone(expired.observations.motion.distance.value)
        self.assertIsNone(expired.observations.motion.arrival_time)

        store = DrivingStateStore("session")
        store.publish_frame(req.frame)
        store.publish_speed(req.speed)
        store.publish_perception(replace(traffic, motion=motion), (missed,), req.sequence, ())
        clock.at = req.frame.meta.received_at
        decider = DilemmaZoneDecisionService(
            store=store, clock=clock, algorithm=KinematicConditions(),
            deceleration_value_reader=FixedDecelerationAdapter(),
            notification_policy=NotificationPolicy(), validation=settings.validation,
            parameters=settings.parameters, evidence=DiscardEvidence(),
        )
        decision = decider.decide().decision
        self.assertEqual(decision.judgement, Judgement.STOP, decision.issues)
        self.assertEqual(decision.valid_until, motion.distance.meta.valid_until)
        last_measurement_ns = measured.input_at.ns
        self.assertGreater(decision.valid_until.ns, last_measurement_ns + 800_000_000)
        self.assertLess(decision.valid_until.ns, last_measurement_ns + 3_000_000_000)
        clock.advance(decision.valid_until.ns - clock.at.ns + 1)
        decision = decider.decide().decision
        self.assertEqual(decision.judgement, Judgement.UNDETERMINED)
        self.assertIn(("expired_input", "distance"), [(i.code, i.detail) for i in decision.issues])

    @unittest.skipUnless(find_spec("numpy"), "requires CPU model dependencies")
    def test_stop_line_prediction_resets_for_ambiguous_passed_or_replaced_input(self):
        for case in ("ambiguous", "past_line", "timeout", "camera_change", "rewind"):
            with self.subTest(case=case):
                distance_filter = StopLineDistanceFilter()

                def observe(n, rows=(), *, provider="video-file"):
                    req = request(n)
                    meta = replace(req.frame.meta, provider_id=provider)
                    req = replace(req, frame=replace(req.frame, meta=meta))
                    mask = bytearray(10_000)
                    for row in rows:
                        mask[row * 100 + 40:row * 100 + 60] = bytes([1]) * 20
                    return road_observations(
                        req, bytes(mask), 100, 100, PROFILE, distance_filter=distance_filter,
                    ).motion.distance

                if case == "timeout":
                    observe(1, (80,))
                    observe(2, (81,))
                    at_limit = observe(32)
                    self.assertGreater(at_limit.value, 0)
                    self.assertEqual(at_limit.meta.valid_until, request(32).frame.meta.aligned_at)
                    self.assertIsNone(observe(33).value)
                    self.assertEqual(observe(34, (80,)).value, 3.0)
                    self.assertIsNone(observe(35).value)
                    continue

                observe(1, (65,))
                observe(2, (78,))
                self.assertIsNotNone(observe(3).value)
                if case == "ambiguous":
                    self.assertEqual(observe(4, (65, 85)).issues[0].code, "ambiguous_stop_line")
                elif case == "past_line":
                    passed = observe(6)
                    self.assertIsNone(passed.value)
                    self.assertEqual(passed.issues[0].code, "predicted_stop_line_passed")
                elif case == "camera_change":
                    self.assertIsNone(observe(4, provider="other-camera").value)
                else:
                    self.assertIsNone(observe(2).value)
                self.assertIsNone(observe(7).value)

    def test_camera_selection_controls_replay_assumptions_and_all_inputs_get_target_settings(
        self,
    ) -> None:
        base = (
            Path(__file__).with_name("fixtures").joinpath("simulation.toml").read_text()
        )
        with TemporaryDirectory() as folder, ExitStack() as resources:
            path = Path(folder) / "app.toml"
            for camera, extra, expected_roi, expects_profile in (
                ("fresh.mp4", "", SignalTargetSettings().signal_roi, True),
                (
                    "/tmp/another.MOV",
                    '\n[replay_approach]\nvideo="older.mp4"\nsignal_roi=[0, 0, 1, 1]',
                    (0, 0, 1, 1),
                    True,
                ),
                (
                    "simulation_fixtures:build_camera",
                    "\n[signal_target]\nsignal_roi=[0.1, 0.2, 0.6, 0.7]",
                    (0.1, 0.2, 0.6, 0.7),
                    False,
                ),
                (
                    "simulation_fixtures:build_camera",
                    "\n[live_approach]\nyellow_duration_s=4.0",
                    SignalTargetSettings().signal_roi,
                    True,
                ),
            ):
                with self.subTest(camera=camera):
                    path.write_text(
                        base.replace("simulation_fixtures:build_camera", camera) + extra
                    )
                    settings = read_settings(path)
                    with (
                        patch("dilemma_zone.adapters.outbound.camera.video_file.VideoFileCamera"),
                        patch(
                            "dilemma_zone.adapter_factory.AdapterContext",
                            wraps=AdapterContext,
                        ) as contexts,
                    ):
                        build_adapters(settings, resources=resources)
                    model_roles = set()
                    for call in contexts.call_args_list:
                        role = call.kwargs["model_id"]
                        if role in ("traffic", "stopline"):
                            model_roles.add(role)
                        if role == "traffic":
                            self.assertEqual(
                                call.kwargs["signal_target"].signal_roi, expected_roi
                            )
                        self.assertEqual(
                            call.kwargs["replay_approach"] is not None,
                            expects_profile and role in ("traffic", "stopline"),
                        )
                    self.assertEqual(model_roles, {"traffic", "stopline"})
            path.write_text(base + "\n[signal_target]\nsignal_roi=[0.7, 0.2, 0.1, 0.5]")
            with self.assertRaises(ValueError):
                read_settings(path)
