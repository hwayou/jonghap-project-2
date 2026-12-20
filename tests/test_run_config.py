import io
import os
import unittest
from contextlib import ExitStack, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from dilemma_zone.adapter_factory import build_adapters
from dilemma_zone.adapters.inbound.runtime.driving import DrivingRuntime
from dilemma_zone.adapters.outbound.evidence.none import DiscardEvidence
from dilemma_zone.headless import main
from dilemma_zone.settings import read_settings

SIMULATION = Path(__file__).parent / "fixtures/simulation.toml"


class RunConfigTests(unittest.TestCase):
    def test_board_config_selects_board_environment(self):
        config_path = SIMULATION.parents[2] / "configs/board.toml"
        with patch.dict(os.environ, {"DILEMMA_BOARD_RUN": "0"}):
            config = read_settings(config_path)
        self.assertEqual(config.view.mode, "display")
        self.assertEqual(config.view.backend, "kms")
        self.assertTrue(config.run.background)
        self.assertEqual(config.run.fps, 15)
        self.assertTrue(config.adapters.camera.endswith("/camera/realsense.py"))
        self.assertTrue(config.adapters.speed.endswith("/speed/imu_only.py"))
        self.assertTrue(config.adapters.traffic.endswith("/traffic/tidl.py"))
        self.assertTrue(config.adapters.stopline.endswith("/stopline/tidl.py"))
        self.assertNotIn("speed", config.model_paths)
        with patch.dict(os.environ, {"DILEMMA_BOARD_RUN": "1"}):
            self.assertEqual(read_settings(config_path), config)

    def test_logging_defaults_and_explicit_disable(self):
        cfg = read_settings(SIMULATION.parents[2] / "configs/board.toml")
        self.assertTrue(cfg.logging.enabled)
        self.assertTrue(cfg.logging.road_test)
        self.assertEqual((cfg.config_dir / cfg.logging.path).resolve(), SIMULATION.parents[2] / "output/drives")
        with TemporaryDirectory() as folder, ExitStack() as resources:
            path = Path(folder) / "config.toml"
            logs = Path(folder) / "logs"
            data = SIMULATION.read_text().replace(
                "simulation_fixtures:build_evidence", "drive_log"
            ) + f'\n[logging]\nenabled = false\npath = "{logs}"\nroad_test = true\nfull_imu = true\n'
            path.write_text(data)
            settings = read_settings(path)
            bindings = build_adapters(settings, resources=resources, config_path=path, road_test=True)
            self.assertIsInstance(bindings.evidence, DiscardEvidence)
            self.assertFalse(logs.exists())
            path.write_text(data.replace("enabled = false", 'enabled = "false"'))
            with self.assertRaisesRegex(ValueError, "boolean"):
                read_settings(path)

    def test_pacing_and_stats_from_config_with_explicit_flag_override(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "config.toml"
            path.write_text(SIMULATION.read_text() + '\n[run]\nfps = 12\nstats = true\nsync = true\n')
            for flags, fps, sync, stats in (([], 12, True, True), (["--fps", "8", "--no-sync", "--no-stats"], 8, False, False)):
                with self.subTest(flags=flags), patch.object(DrivingRuntime, "run") as run, redirect_stdout(io.StringIO()) as out:
                    self.assertEqual(main(["--config", str(path), *flags]), 0)
                    self.assertEqual(run.call_args.kwargs["fps"], fps)
                    self.assertIs(run.call_args.kwargs["sync"], sync)
                    self.assertEqual('"run_stats"' in out.getvalue(), stats)

    def test_board_marker_does_not_change_execution_defaults(self):
        with (
            patch.dict(os.environ, {"DILEMMA_BOARD_RUN": "1"}),
            patch.object(DrivingRuntime, "run") as run,
            redirect_stdout(io.StringIO()) as out,
        ):
            self.assertEqual(main(["--config", str(SIMULATION)]), 0)
        self.assertEqual(run.call_args.kwargs["fps"], 30.0)
        self.assertNotIn('"run_stats"', out.getvalue())
