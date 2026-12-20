import os
import pty
import unittest
from contextlib import ExitStack, redirect_stdout
from dataclasses import replace
from datetime import UTC, datetime
from functools import reduce
from importlib.util import find_spec
from io import StringIO
from operator import xor
from pathlib import Path
from unittest.mock import patch

from simulation_fixtures import ManualClock

from dilemma_zone.adapter_factory import build_adapters
from dilemma_zone.application.ports.speed.port import ReadSpeedObservationPort
from dilemma_zone.bootstrap import build_application
from dilemma_zone.settings import read_settings

ROOT = Path(__file__).resolve().parents[1]
SIM = ROOT / "tests/fixtures/simulation.toml"


def sentence(body):
    data = body.encode()
    return b"$" + data + f"*{reduce(xor, data, 0):02X}\r\n".encode()


class SpeedSourceTests(unittest.TestCase):
    def test_serial_gps_partial_fix_stale_time_and_fix_loss(self):
        master, slave = pty.openpty()
        self.addCleanup(os.close, master)
        self.addCleanup(os.close, slave)
        base = read_settings(SIM)
        settings = replace(base, adapters=replace(base.adapters, speed="gps"),
                           adapter_options={"speed": {"device": os.ttyname(slave)}})
        valid = sentence("GNRMC,123456.250,A,,,,,10.0,,081226,,,A")
        fix = datetime(2026, 12, 8, 12, 34, 56, tzinfo=UTC)
        ns = int(fix.timestamp()) * 10**9 + 250_000_000
        with ExitStack() as resources, patch("dilemma_zone.adapters.outbound.speed.gps.time_ns",
                                              return_value=ns+100_000_000):
            bindings = build_adapters(settings, resources=resources)
            app = build_application(bindings, settings)
            self.assertIsInstance(bindings.speed, ReadSpeedObservationPort)
            self.assertIsNone(bindings.frame_input)
            os.write(master, valid[:10])
            self.assertIsNone(bindings.speed.read_speed())
            os.write(master, valid[10:])
            speed = app.runtime.collect_hardware().speed
            self.assertAlmostEqual(speed.value, 10*1852/3600)
            self.assertEqual(speed.meta.source_at.ns, ns)
            self.assertEqual(speed.meta.aligned_at.ns, bindings.clock.now().ns-100_000_000)
            self.assertIsNone(bindings.speed.read_speed())
            for invalid in (valid[:-4]+b"00\r\n", sentence("GNRMC,123456.250,V,,,,,10.0,,081226,,,N")):
                os.write(master, invalid)
                failed = app.runtime.collect_hardware().speed
                self.assertIsNone(failed.value)
                self.assertEqual(failed.issues[0].code, "gps_speed_unavailable")

    @unittest.skipUnless(find_spec("onnxruntime") and find_spec("PIL"), "requires CPU inference")
    def test_flexinet_is_a_speed_reader_without_model_path_mode_switch(self):
        base = read_settings(SIM)
        settings = replace(base, config_dir=ROOT / "configs", adapters=replace(base.adapters, speed="flexinet"))
        with ExitStack() as stack, redirect_stdout(StringIO()):
            bindings = build_adapters(settings, resources=stack)
            self.assertIsInstance(bindings.speed, ReadSpeedObservationPort)
            self.assertIsInstance(bindings.clock, ManualClock)
            app = build_application(bindings, settings)
            for _ in range(13):
                app.runtime.run_once()
                bindings.clock.advance(500_000_000)
            speed = app.store.snapshot().speed
            self.assertIsNotNone(speed.value)
            self.assertGreaterEqual(speed.value, 0)
            self.assertFalse(speed.issues)
            self.assertEqual(bindings.speed.window_stats()["succeeded"], 1)
            self.assertEqual(speed.meta.lookahead_ns, 3_000_000_000)
