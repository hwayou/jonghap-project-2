import unittest
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from unittest.mock import MagicMock, Mock, patch

from simulation_fixtures import ManualClock, SyntheticCamera

from dilemma_zone.adapter_factory import build_adapters
from dilemma_zone.adapter_plugins import AdapterContext
from dilemma_zone.adapters.outbound.accelerometer import Vector3
from dilemma_zone.adapters.outbound.camera._accelerometer import RealSenseAccelerometer
from dilemma_zone.adapters.outbound.speed.visual_imu import VisualImuSpeed
from dilemma_zone.application.ports.common.dto import Observation, TimePoint
from dilemma_zone.application.ports.speed.dto import CenterFrameSpeed, SpeedWindowSpec
from dilemma_zone.bootstrap import build_application
from dilemma_zone.settings import read_settings


class VideoModel:
    window = SpeedWindowSpec(radius=1, period_ns=100_000_000)

    def __init__(self, context: AdapterContext):
        self.clock = context.clock

    def estimate_speed(self, request):
        return CenterFrameSpeed(
            value=10.0,
            lookahead_ns=self.window.period_ns,
            meta=replace(
                request.reference_frame.meta,
                provider_id="video",
                received_at=self.clock.now(),
            ),
        )


class VisualImuTests(unittest.TestCase):
    def setUp(self):
        self.clock = ManualClock(TimePoint(clock_id="app", ns=0))
        self.camera = SyntheticCamera(self.clock, "test")
        self.reader = Mock()
        self.reader.read_accelerations.return_value = ()
        self.adapter = VisualImuSpeed(
            Mock(window=VideoModel.window),
            self.reader,
            self.clock,
            forward_axis="z",
            rest_accel_mps2=0,
            max_gap_s=0.15,
            max_anchor_age_s=1,
        )

    def frame(self, ms):
        self.clock.at = TimePoint(clock_id="app", ns=ms * 1_000_000)
        return self.camera.read_frames()[0]

    def sample(self, frame, a):
        return Observation(
            meta=replace(frame.meta, record_id="imu-" + frame.meta.record_id),
            value=Vector3(x=0.0, y=-9.81, z=a),
        )

    def tick(self, ms, a):
        frame = self.frame(ms)
        self.reader.read_accelerations.return_value = (self.sample(frame, a),)
        return frame, self.adapter.predict(frame)

    def anchor(self, frame, speed):
        return CenterFrameSpeed(
            value=speed,
            lookahead_ns=100_000_000,
            meta=replace(frame.meta, provider_id="video", received_at=self.clock.now()),
        )

    def test_delayed_imu_correction_and_one_second_ticks(self):
        self.adapter.max_age_ns = 10_000_000_000
        ref, _ = self.tick(0, 2)
        for ms in range(100, 601, 100):
            frame, before = self.tick(ms, 2)
            self.assertIsNone(before)
        anchor = self.anchor(ref, 5)
        corrected = self.adapter.correct(anchor, ref)
        self.assertEqual(corrected.meta.source_at, frame.meta.source_at)
        self.assertEqual(corrected.visual_anchor, anchor.meta)
        self.assertEqual(corrected.meta.provider_id, "visual-imu-speed")
        self.assertAlmostEqual(corrected.value, 6.2, delta=0.15)
        for ms in range(700, 1600, 100):
            _, value = self.tick(ms, 2)
            self.assertIsNone(value)
        next_frame, value = self.tick(1600, 2)
        self.assertEqual(value.meta.source_at, next_frame.meta.source_at)
        self.assertAlmostEqual(value.value, 8.2, delta=0.2)
        self.assertIsNone(self.adapter.correct(anchor, ref))

    def test_video_only_delayed_correction_uses_video_time_and_wall_cadence(self):
        self.adapter.reader = None
        self.adapter.max_age_ns = 10_000_000_000

        def replay(wall_ms, video_ms):
            frame = self.frame(wall_ms)
            return replace(
                frame,
                meta=replace(
                    frame.meta,
                    origin="replay",
                    source_at=TimePoint(clock_id="video", ns=video_ms * 1_000_000),
                    aligned_at=frame.meta.source_at,
                ),
            )

        start = replay(0, 0)
        self.assertIsNone(self.adapter.predict(start))
        second = replay(4000, 2000)
        self.adapter.predict(second)
        self.assertEqual(self.adapter.correct(self.anchor(start, 10), start).value, 10)
        latest = replay(5000, 3000)
        self.assertEqual(self.adapter.predict(latest).value, 10)
        result = self.adapter.correct(self.anchor(second, 14), second)
        # At t=2, prior Pvv=23/3, Pva=4; innovation=4 and S=26/3.
        self.assertAlmostEqual(result.value, 10 + (23 + 12) * 4 / 26)
        self.assertEqual(result.meta.source_at, latest.meta.source_at)
        self.assertEqual(result.meta.aligned_at, latest.meta.aligned_at)
        self.assertEqual(result.visual_anchor.source_at, second.meta.source_at)
        self.assertIsNone(self.adapter.predict(replay(5999, 3500)))
        result = self.adapter.predict(replay(6000, 4000))
        self.assertAlmostEqual(result.value, 10 + (23 + 24) * 4 / 26)
        self.assertEqual(result.meta.provider_id, "visual-kalman-speed")
        self.assertIsNone(self.adapter.predict(replay(6001, 4001)))

    def test_gap_uses_filter_and_old_anchor_is_flagged(self):
        ref, _ = self.tick(0, 1)
        self.adapter.correct(self.anchor(ref, 10), ref)
        self.tick(100, 1)
        _, prediction = self.tick(1000, 20)
        self.assertEqual(prediction.meta.provider_id, "visual-kalman-speed")
        self.assertEqual(prediction.value, 10)
        _, stale = self.tick(2000, 0)
        self.assertEqual(stale.issues[0].code, "expired_input")
        self.assertGreater(stale.variance_m2_s2, prediction.variance_m2_s2)

    def test_longer_anchor_limit_requires_continuous_imu_and_still_expires(self):
        for drop in (True, False):
            with self.subTest(drop=drop):
                self.adapter = VisualImuSpeed(
                    Mock(), self.reader, self.clock, forward_axis="z", rest_accel_mps2=0,
                    max_gap_s=0.15, max_anchor_age_s=1, max_imu_anchor_age_s=2,
                )
                ref, _ = self.tick(0, 1)
                self.adapter.correct(self.anchor(ref, 5), ref)
                for ms in range(100, 2001, 100):
                    if drop and ms == 1800:
                        continue
                    _, prediction = self.tick(ms, 1)
                if drop:
                    self.assertEqual(prediction.meta.provider_id, "visual-kalman-speed")
                    self.assertEqual(prediction.issues[0].code, "expired_input")
                else:
                    self.assertEqual(prediction.meta.provider_id, "visual-imu-speed")
                    self.assertFalse(prediction.issues)
                    self.assertGreater(prediction.value, 6)
                for ms in range(2100, 3001, 100):
                    _, expired = self.tick(ms, 1)
                self.assertEqual(expired.issues[0].code, "expired_input")

    def test_stationary_bias_axis_and_nonnegative_speed(self):
        self.adapter = VisualImuSpeed(
            Mock(),
            self.reader,
            self.clock,
            forward_axis="-z",
            rest_accel_mps2=None,
            max_gap_s=0.15,
            max_anchor_age_s=3,
        )
        for ms in range(0, 1101, 100):
            ref, _ = self.tick(ms, 1.0)
        self.assertAlmostEqual(self.adapter.bias, -1.0)
        self.adapter.correct(self.anchor(ref, 1.0), ref)
        for ms in range(1200, 2101, 100):
            _, value = self.tick(ms, 1.0)
        self.assertAlmostEqual(value.value, 1.0)
        for ms in range(2200, 3101, 100):
            _, value = self.tick(ms, 40.0)
        self.assertEqual(value.value, 0)

    def test_invalid_imu_or_camera_switch_cannot_refresh_old_speed(self):
        old, _ = self.tick(0, 1.0)
        self.adapter.correct(self.anchor(old, 3.0), old)
        frame = self.frame(100)
        sample = self.sample(frame, 20.0)
        self.reader.read_accelerations.return_value = (
            replace(sample, meta=replace(sample.meta, session_id="other")),
            replace(
                sample,
                meta=replace(sample.meta, aligned_at=TimePoint(clock_id="other", ns=1)),
            ),
            replace(
                sample,
                meta=replace(
                    sample.meta, received_at=TimePoint(clock_id="app", ns=10**10)
                ),
            ),
        )
        self.assertIsNone(self.adapter.predict(frame))
        new = replace(frame, meta=replace(frame.meta, calibration_id="new-calibration"))
        self.assertIsNone(self.adapter.predict(new).value)
        self.assertIsNone(self.adapter.correct(self.anchor(old, 3.0), old))

    def test_selected_adapter_publishes_between_windows_through_capture(self):
        settings = read_settings(Path(__file__).parent / "fixtures/simulation.toml")
        settings = replace(
            settings,
            adapters=replace(
                settings.adapters,
                speed="visual_imu",
                output="simulation_fixtures:build_output",
            ),
            model_paths={"speed": Path("video.onnx")},
            adapter_options={
                "speed": {
                    "visual_adapter": __name__ + ":VideoModel",
                    "rest_accel_mps2": 0.0,
                }
            },
        )
        with (
            ExitStack() as stack,
            patch.object(
                SyntheticCamera,
                "open_accelerometer",
                return_value=self.reader,
                create=True,
            ),
        ):
            adapters = build_adapters(settings, resources=stack)
            app = build_application(adapters, settings)
            for offset in (0, 100, 200, 250):
                if offset:
                    adapters.clock.advance((50 if offset == 250 else 100) * 1_000_000)
                sample = self.sample(self.frame(offset), 2)
                at = adapters.clock.now()
                self.reader.read_accelerations.return_value = (
                    replace(
                        sample,
                        meta=replace(
                            sample.meta,
                            session_id=settings.session_id,
                            source_at=at,
                            aligned_at=at,
                            received_at=at,
                        ),
                    ),
                )
                app.runtime.run_once()
                speed = app.store.snapshot().speed
                if offset < 200:
                    self.assertIsNone(speed)
                else:
                    self.assertAlmostEqual(speed.value, 10.2, delta=0.06)
                    self.assertEqual(
                        speed.meta.source_at.ns,
                        at.ns if offset == 200 else at.ns - 50_000_000,
                    )
                    self.assertEqual(speed.meta.provider_id, "visual-imu-speed")


class AccelerometerReaderTests(unittest.TestCase):
    def test_motion_sensor_on_camera_device_and_clock_mapping(self):
        rs, device, sensor, profile, frame = (MagicMock() for _ in range(5))
        device.query_sensors.return_value = [sensor]
        sensor.get_stream_profiles.return_value = [profile]
        profile.stream_type.return_value = rs.stream.accel
        profile.format.return_value = rs.format.motion_xyz32f
        queue = rs.frame_queue.return_value
        queue.size.return_value = 1
        queue.poll_for_frame.return_value = frame
        frame.get_frame_timestamp_domain.return_value = rs.timestamp_domain.global_time
        frame.get_timestamp.return_value = 2000
        frame.as_motion_frame.return_value.get_motion_data.return_value = Vector3(
            x=1.0, y=2.0, z=3.0
        )
        clock = ManualClock(TimePoint(clock_id="app", ns=1_000_000_000))
        with (
            ExitStack() as stack,
            patch(
                "dilemma_zone.adapters.outbound.camera._accelerometer.time_ns",
                return_value=2_010_000_000,
            ),
        ):
            reader = RealSenseAccelerometer(rs, device, clock, "s", "cam", stack)
            (sample,) = reader.read_accelerations()
            self.assertEqual(sample.value.z, 3.0)
            self.assertEqual(sample.meta.aligned_at.ns, 990_000_000)
            frame.get_frame_timestamp_domain.return_value = (
                rs.timestamp_domain.hardware_clock
            )
            self.assertEqual(reader.read_accelerations(), ())
        sensor.open.assert_called_once_with(profile)
        sensor.start.assert_called_once_with(queue)
        sensor.stop.assert_called_once()
        sensor.close.assert_called_once()
