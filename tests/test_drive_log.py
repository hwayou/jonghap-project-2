import csv
import json
import socket
import unittest
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic_ns
from uuid import uuid4

from dilemma_zone.adapters.outbound.evidence.drive_log import DriveLog, SECOND, has_first_drive, socket_name
from dilemma_zone.drive_cli import send_mark
from dilemma_zone.drive_report import assess
from dilemma_zone.settings import read_settings

CFG = Path(__file__).resolve().parents[1] / "config.toml"


class DriveLogTests(unittest.TestCase):
    def test_window_keeps_five_seconds_each_side_and_merges_overlaps(self):
        with TemporaryDirectory() as tmp, ExitStack() as files:
            log = DriveLog(Path(tmp))
            log.start_ns = 0
            log.full = False
            log.streams = {name: files.enter_context((Path(tmp)/name).open("w+"))
                           for name in ("detail.jsonl", "events.jsonl")}
            for sec in range(24):
                log._detail(sec*SECOND, "frame", {"seq": sec})
                if sec in (8, 15):
                    log._event(sec*SECOND, "yellow")
            stream = log.streams["detail.jsonl"]
            stream.seek(0)
            self.assertEqual([json.loads(line)["seq"] for line in stream], list(range(3, 21)))

    def test_marker_ack_is_durable_and_stationary_check_does_not_consume_first_trip(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = read_settings(CFG, board=True)
            with ExitStack() as stack:
                log = DriveLog(root)
                log.start(settings, CFG, "live_check", True, stack)
                with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as s:
                    s.settimeout(3)
                    s.bind("\0trip-test-"+uuid4().hex)
                    s.connect(socket_name(log.manifest["run_id"]))
                    s.send(json.dumps(dict(kind="check", source="test", t_ns=monotonic_ns())).encode())
                    self.assertEqual(s.recv(128), b"saved")
                checkpoint = json.loads((log.path/"run.json").read_text())
                self.assertEqual(checkpoint["totals"]["observer_check"], 1)
                self.assertGreater(checkpoint["durable_bytes"]["reference.csv"], 60)
            self.assertEqual(json.loads((log.path/"run.json").read_text())["status"], "completed")
            self.assertFalse(has_first_drive(root))
            with ExitStack() as stack:
                first = DriveLog(root)
                first.start(settings, CFG, "road_test", False, stack)
                self.assertTrue(first.full)
                first.manifest["origin"] = "live"
                first.totals.update(imu_saved=100, observer_departure=1)
            self.assertTrue(has_first_drive(root))
            with ExitStack() as stack:
                later = DriveLog(root)
                later.start(settings, CFG, "road_test", False, stack)
                self.assertFalse(later.full)

    def test_observer_can_mark_a_stop_the_estimator_missed_and_supply_a_reference(self):
        with TemporaryDirectory() as tmp:
            log = DriveLog(Path(tmp))
            with ExitStack() as stack:
                log.start(read_settings(CFG, board=True), CFG, "road_test", False, stack)
                log._send("speed", (4.0, (), ()))
                for kind in ("departure", "stop"):
                    send_mark(log.manifest["run_id"], kind, "passenger")
                send_mark(log.manifest["run_id"], "speed", "speedometer", 0)
            events = [json.loads(l) for l in (log.path/"events.jsonl").read_text().splitlines()]
            stop = next(row for row in events if row["event"] == "observer_stop")
            self.assertEqual(stop["estimate_mps"], 4.0)
            self.assertEqual(assess(log.path)["external_speed_samples"], 1)
            # A partially written tail after power loss must not be counted as a new event.
            with (log.path/"events.jsonl").open("a") as f:
                f.write('{"partial":')
            self.assertEqual(assess(log.path)["observer_marks"], ["departure", "speed", "stop"])

    def test_raw_imu_preserves_pre_zero_and_missing_speed(self):
        with TemporaryDirectory() as tmp, ExitStack() as stack:
            log = DriveLog(Path(tmp))
            log.start(read_settings(CFG, board=True), CFG, "live_check", True, stack)
            now = monotonic_ns()
            rows = [(now+i, f"accel-{i}", now+i, now+i, now+i, 0, -9.81, .1, 1, bias,
                     0, pre, speed, state) for i, (pre, speed, state, bias) in
                    enumerate(((.4,.4,"moving",.1),(.12,0,"stopped",.3),(None,None,"lost",.3)))]
            log.imu_batch(rows)
            stack.close()
            with (log.path/"imu.csv").open() as stream:
                saved = list(csv.DictReader(stream))
            self.assertEqual([r["speed_mps"] for r in saved], ["0.4", "0", ""])
            stop = next(row for row in map(json.loads,(log.path/"events.jsonl").read_text().splitlines())
                        if row["event"] == "imu_stopped")
            self.assertEqual(stop["pre_zero_mps"], .12)
            self.assertEqual(stop["previous_bias_mps2"], .1)
            self.assertEqual(stop["bias_mps2"], .3)
            self.assertEqual(stop["reason"], "stable_acceleration")
