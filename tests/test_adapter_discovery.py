import sys
import unittest
from contextlib import ExitStack
from dataclasses import replace
from importlib.metadata import EntryPoint
from os.path import relpath
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType
from unittest.mock import patch

from dilemma_zone.adapter_factory import build_adapters
from dilemma_zone.adapter_plugins import available_adapters, load_adapter_factory
from dilemma_zone.adapters.outbound import camera
from dilemma_zone.adapters.outbound.clock._replay import ReplayFrameClock
from dilemma_zone.settings import read_settings


class AdapterDiscoveryTests(unittest.TestCase):
    def test_new_module_and_installed_plugins_are_discovered_without_loading_them(
        self,
    ) -> None:
        group = "dilemma_zone.adapters"
        plugins = (
            EntryPoint(name="camera.board", value="vendor:build", group=group),
            EntryPoint(name="model_1.vendor", value="vendor:model", group=group),
        )
        with (
            TemporaryDirectory() as folder,
            patch("dilemma_zone.adapter_plugins.entry_points", return_value=plugins),
        ):
            (Path(folder) / "example.py").write_text(
                "raise AssertionError('module imported during discovery')"
            )
            (Path(folder) / "_driver.py").touch()
            with patch.object(camera, "__path__", [folder]):
                self.assertEqual(
                    available_adapters("camera", config_dir=Path(folder)),
                    ("board", "example.py"),
                )
            traffic = relpath(
                Path(camera.__path__[0]).parent / "model_inference/traffic/onnx.py"
            )
            self.assertIn(traffic, available_adapters("traffic"))
            self.assertIn("vendor", available_adapters("traffic"))
            self.assertNotIn("board", available_adapters("traffic"))
            self.assertNotIn(traffic, available_adapters("stopline"))
            with self.assertRaisesRegex(ValueError, "unsupported stopline adapter"):
                load_adapter_factory("stopline", traffic)

    def test_builtin_selectors_load_and_old_toml_paths_resolve_to_the_same_factories(
        self,
    ) -> None:
        with patch("dilemma_zone.adapter_plugins.entry_points", return_value=()):
            prefix = "dilemma_zone.adapters.outbound."
            for role, old, module in (
                ("clock", prefix + "monotonic_clock:MonotonicClock", "clock.monotonic"),
                (
                    "traffic",
                    prefix + "traffic_model:TrafficModelAdapter",
                    "model_inference.traffic.onnx",
                ),
                (
                    "stopline",
                    prefix + "stopline_model:StopLineModelAdapter",
                    "model_inference.stopline.onnx",
                ),
                ("speed", prefix + "flexinet_speed:FlexiNetSpeed", "speed.configured"),
                (
                    "deceleration",
                    prefix + "deceleration:FixedDecelerationAdapter",
                    "deceleration.fixed",
                ),
                (
                    "algorithm",
                    prefix + "kinematic:KinematicConditions",
                    "dilemma_zone_conditions.kinematic",
                ),
                (
                    "notification",
                    prefix + "notification:DiscardNotifications",
                    "notification.discard",
                ),
                ("output", prefix + "console:ConsoleOutput", "output.console"),
                ("evidence", prefix + "evidence:JsonlEvidence", "evidence.jsonl"),
                ("evidence", "none", "evidence.none"),
            ):
                with self.subTest(role=role, old=old):
                    selector = f"{prefix}{module}"
                    file = Path(camera.__path__[0]).parent / (
                        module.replace(".", "/") + ".py"
                    )
                    config_dir = Path(__file__).parent / "fixtures"
                    relative = relpath(file, config_dir)
                    self.assertIn(
                        relative, available_adapters(role, config_dir=config_dir)
                    )
                    factory = load_adapter_factory(
                        role, relative, config_dir=config_dir
                    )
                    self.assertIs(load_adapter_factory(role, selector), factory)
                    for spelling in (
                        module.rsplit(".", 1)[-1],
                        selector + ":build",
                        old,
                    ):
                        self.assertIs(load_adapter_factory(role, spelling), factory)

    def test_discovered_camera_uses_file_options_replay_clock_and_session_lifetime(
        self,
    ) -> None:
        settings = read_settings(
            Path(__file__).with_name("fixtures") / "simulation.toml"
        )
        module = "dilemma_zone.adapters.outbound.camera.video_file"
        (file,) = [
            name
            for name in available_adapters("camera", config_dir=settings.config_dir)
            if name.endswith("/video_file.py")
        ]
        for selector in ("video_file", module, module + ":build", file):
            configured = replace(
                settings,
                adapters=replace(settings.adapters, camera=selector),
                adapter_options={"camera": {"path": "drive.mp4"}},
            )
            with (
                self.subTest(selector=selector),
                patch(module + ".VideoFileCamera") as camera,
            ):
                with ExitStack() as resources:
                    bindings = build_adapters(
                        configured, resources=resources, sync=True
                    )
                    self.assertIsInstance(bindings.clock, ReplayFrameClock)
                    camera.assert_called_once_with(
                        "drive.mp4",
                        bindings.clock,
                        config_dir=settings.config_dir,
                        session_id=settings.session_id,
                    )
                    self.assertIs(bindings.camera, camera.return_value)
                camera.return_value.close.assert_called_once_with()

    def test_relative_camera_file_outside_project_keeps_local_imports_and_is_not_video(
        self,
    ) -> None:
        base = (
            Path(__file__).with_name("fixtures").joinpath("simulation.toml").read_text()
        )
        with TemporaryDirectory() as folder:
            root = Path(folder)
            config_dir = root / "settings" / "board"
            config_dir.mkdir(parents=True)
            board = root / "drivers" / "board"
            board.mkdir(parents=True)
            (board / "__init__.py").write_text('LABEL = "board camera"')
            (board / "camera.py").write_text(
                "from . import LABEL\n"
                "class Camera:\n"
                "    def read_frames(self):\n"
                "        from .helpers import frames\n"
                "        return frames()\n"
                "def build(context):\n"
                "    assert LABEL == 'board camera'\n"
                "    return Camera()\n"
            )
            (board / "helpers.py").write_text("def frames(): return ()")
            config = config_dir / "config.toml"
            config.write_text(
                base.replace(
                    "simulation_fixtures:build_camera", "../../drivers/board/camera.py"
                )
            )
            with ExitStack() as resources:
                bindings = build_adapters(
                    read_settings(config), resources=resources, sync=True
                )
                self.assertNotIsInstance(bindings.clock, ReplayFrameClock)
                self.assertEqual(bindings.camera.read_frames(), ())

            other = root / "other" / "camera.py"
            other.parent.mkdir()
            other.write_text("def build(ctx): return 'second camera'")
            first = load_adapter_factory(
                "camera", "../../drivers/board/camera.py", config_dir=config_dir
            )
            self.assertIs(
                first, load_adapter_factory("camera", str(board / "camera.py"))
            )
            self.assertIsNot(first, load_adapter_factory("camera", str(other)))
            with self.assertRaises(FileNotFoundError):
                load_adapter_factory(
                    "camera", "../../missing/camera.py", config_dir=config_dir
                )

    def test_external_module_defaults_to_build_and_registered_id_keeps_precedence(
        self,
    ) -> None:
        external = ModuleType("board_driver")

        def default_factory(context: object) -> object:
            return context

        def custom_factory(context: object) -> object:
            return object()

        external.__dict__.update(build=default_factory, custom=custom_factory)
        group = "dilemma_zone.adapters"
        entry = EntryPoint(
            name="camera.board_driver", value="board_driver:custom", group=group
        )
        with patch.dict(
            sys.modules, {"board_driver": external, "vendor.sensor": external}
        ):
            with patch("dilemma_zone.adapter_plugins.entry_points", return_value=()):
                for name in ("board_driver", "vendor.sensor"):
                    self.assertIs(load_adapter_factory("camera", name), default_factory)
                    self.assertIs(
                        load_adapter_factory("camera", name + ":custom"), custom_factory
                    )
                del external.__dict__["build"]
                with self.assertRaisesRegex(TypeError, "build"):
                    load_adapter_factory("camera", "board_driver")
            with patch(
                "dilemma_zone.adapter_plugins.entry_points", return_value=(entry,)
            ):
                self.assertIs(
                    load_adapter_factory("camera", "board_driver"), custom_factory
                )
