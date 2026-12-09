import math
import unittest
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

from simulation_fixtures import ManualClock, SyntheticCamera

from dilemma_zone.adapter_factory import build_adapters
from dilemma_zone.adapter_plugins import AdapterContext
from dilemma_zone.adapters.outbound.accelerometer import Vector3
from dilemma_zone.adapters.outbound.speed.imu_only import InertialSpeed
from dilemma_zone.application.ports.common.dto import Observation, ObservationMeta, TimePoint
from dilemma_zone.bootstrap import build_application
from dilemma_zone.settings import read_settings


class InertialSpeedTests(unittest.TestCase):
    def setUp(self):
        self.clock = ManualClock(TimePoint(clock_id="app", ns=0))
        self.reader = Mock()
        self.resources = ExitStack()
        self.addCleanup(self.resources.close)
        self.context = AdapterContext(session_id="test", clock=self.clock, config_dir=Path("."),
                                      options={}, resources=self.resources)
        self.speed = InertialSpeed(self.context, self.reader)

    def tick(self, accel, ms=10, *, provider="sensor"):
        self.clock.advance(ms * 1_000_000)
        at = self.clock.now()
        meta = ObservationMeta(session_id="test", record_id=str(at.ns), provider_id=provider,
                               source_at=at, aligned_at=at, received_at=at, origin="live")
        self.reader.read_accelerations.return_value = (
            Observation(meta=meta, value=Vector3(x=0, y=-9.81, z=0.25 + accel)),
        )
        return self.speed.read_speed()

    def rest(self):
        for i in range(160):
            obs = self.tick(0.25 * math.sin(i * math.pi / 2))
        self.assertEqual(obs.value, 0.0)
        self.assertFalse(obs.issues)
        self.assertEqual(obs.meta.provider_id, "imu-speed")

    def test_rest_vibration_constant_acceleration_cruise_and_braking(self):
        self.assertEqual(self.tick(0).issues[0].code, "imu_calibrating")
        self.rest()
        for _ in range(200):
            self.tick(1.5)
        for i in range(300):
            cruise = self.tick(0.2 * math.sin(i * math.pi / 2))
        self.assertAlmostEqual(cruise.value, 3.0, delta=0.08)
        for _ in range(200):
            self.tick(-1.5)
        for _ in range(45):
            pending = self.tick(0)
        self.assertGreater(pending.value, 0)
        for _ in range(550):
            stopped = self.tick(0)
        self.assertEqual(stopped.value, 0.0)
        for _ in range(120):
            moving = self.tick(1)
        self.assertGreater(moving.value, 0.8)

    def test_slow_coasting_without_braking_is_not_a_stop(self):
        self.rest()
        for _ in range(25):
            self.tick(1)
        for _ in range(300):
            obs = self.tick(0)
        self.assertGreater(obs.value, 0.15)
        self.assertLess(obs.value, 0.35)

    def test_stable_offset_for_five_seconds_zeroes_speed_and_recalibrates_once(self):
        self.rest()
        for _ in range(200):
            self.tick(1.5)
        for _ in range(490):
            pending = self.tick(0.8)
        self.assertGreater(pending.value, 3)
        corrections = []
        for _ in range(650):
            stopped = self.tick(0.8)
            if self.speed.pre_zero is not None:
                corrections.append(self.speed.pre_zero)
        self.assertEqual(len(corrections), 1)
        self.assertGreater(corrections[0], 3)
        self.assertAlmostEqual(self.speed.bias, 1.05, places=6)
        self.assertEqual(stopped.value, 0)
        for _ in range(100):
            moving = self.tick(1.8)
        self.assertGreater(moving.value, 0.8)

    def test_acceleration_change_restarts_the_five_second_window(self):
        self.rest()
        for offset in (0.8, 1.5):
            for _ in range(480):
                obs = self.tick(offset)
                self.assertIsNone(self.speed.pre_zero)
            self.assertGreater(obs.value, 0)
        for _ in range(140):
            obs = self.tick(1.5)
        self.assertAlmostEqual(self.speed.bias, 1.75, places=6)
        self.assertEqual(obs.value, 0)

    def test_gap_and_sensor_change_do_not_invent_a_new_zero(self):
        for event in ("gap", "new sensor"):
            with self.subTest(event=event):
                self.speed = InertialSpeed(self.context, self.reader)
                self.rest()
                for _ in range(100):
                    self.tick(1)
                provider = "sensor"
                if event == "gap":
                    self.reader.read_accelerations.return_value = ()
                    self.clock.advance(300_000_000)
                    obs = self.speed.read_speed()
                else:
                    provider = "other"
                    obs = self.tick(0, provider=provider)
                self.assertIsNone(obs.value)
                self.assertEqual(obs.issues[0].code, "imu_speed_reference_lost")
                for _ in range(140):
                    obs = self.tick(0, provider=provider)
                self.assertIsNone(obs.value)

    def test_board_settings_select_sensor_path_without_a_speed_worker(self):
        root = Path(__file__).resolve().parents[1]
        live = read_settings(root / "config.toml", board=True)
        self.assertTrue(live.adapters.camera.endswith("/realsense.py"))
        self.assertTrue(live.adapters.speed.endswith("/imu_only.py"))
        self.assertNotIn("speed", live.model_paths)
        sim = read_settings(root / "tests/fixtures/simulation.toml")
        settings = replace(sim, adapters=replace(sim.adapters, speed="imu_only"))
        with patch.object(SyntheticCamera, "open_accelerometer", return_value=self.reader, create=True):
            adapters = build_adapters(settings, resources=self.resources)
            self.assertIsInstance(adapters.speed, InertialSpeed)
            self.assertIs(build_application(adapters, settings).runtime.collector.vehicle_speed_reader, adapters.speed)
            self.assertIsNone(adapters.frame_input)
            self.assertEqual(set(adapters.models), {"traffic", "stopline"})
