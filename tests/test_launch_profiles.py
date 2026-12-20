import json
import os
import subprocess
import sys
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from dilemma_zone import drive_cli
from dilemma_zone.settings import DEFAULT_CONFIG_PATH, read_settings

ROOT = Path(__file__).resolve().parents[1]


class LaunchProfileTests(unittest.TestCase):
    def test_desktop_replays_a_bundled_video_without_board_or_logging(self):
        settings = read_settings(ROOT / "configs/desktop.toml")
        self.assertTrue(settings.run.sync)
        self.assertFalse(settings.run.background)
        self.assertFalse(settings.logging.enabled)
        self.assertIsNone(settings.cpu_quota_percent)
        self.assertEqual(settings.view.mode, "window")
        self.assertTrue((settings.config_dir / settings.adapters.camera).is_file())
        self.assertEqual(set(settings.model_paths), {"speed", "traffic", "stopline"})
        for role, path in settings.model_paths.items():
            self.assertTrue((settings.config_dir / path).is_file())
            self.assertTrue(getattr(settings.adapters, role).endswith("/onnx.py"))

    def test_board_launch_passes_the_board_profile_to_systemd(self):
        with (
            patch.object(sys, "argv", ["drive_cli", "launch"]),
            patch("pathlib.Path.cwd", return_value=ROOT),
            patch.object(drive_cli.subprocess, "run", side_effect=OSError("mock")) as run,
            patch.object(sys, "stderr"),
            self.assertRaises(SystemExit),
        ):
            drive_cli.main()
        command = run.call_args.args[0]
        self.assertEqual(command[0], "systemd-run")
        self.assertEqual(command[-2:], ["--config", str(ROOT / DEFAULT_CONFIG_PATH)])

    @unittest.skipUnless(
        all(find_spec(dep) for dep in ("cv2", "onnxruntime", "PIL", "numpy")),
        "requires replay and cpu-inference",
    )
    def test_demo_from_another_directory_runs_both_models_without_a_screen(self):
        with TemporaryDirectory() as folder:
            proc = subprocess.run(
                [str(ROOT / "run"), "demo", "--no-window", "--frames", "3"],
                cwd=folder,
                env={**os.environ, "DILEMMA_PYTHON": sys.executable},
                capture_output=True, text=True, timeout=60,
            )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        stats = json.loads(proc.stdout.splitlines()[-1])
        self.assertEqual(stats["status"], "completed")
        self.assertEqual(stats["captured_frames"], 3)
        for role in ("traffic", "stopline"):
            self.assertEqual(stats["models"][role]["succeeded"], 3)
            self.assertEqual(stats["models"][role]["failed"], 0)
