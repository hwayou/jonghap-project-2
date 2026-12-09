import os
import sys
import unittest
from contextlib import ExitStack
from dataclasses import replace
from hashlib import sha256
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from simulation_fixtures import ManualClock

from dilemma_zone.adapter_factory import build_adapters
from dilemma_zone.adapter_plugins import (
    AdapterContext,
    available_adapters,
    load_adapter_factory,
)
from dilemma_zone.adapters.outbound.common.onnx_bundle import (
    TIDL_PROVIDER,
    create_session,
)
from dilemma_zone.adapters.outbound.model_inference.stopline.onnx import (
    StopLineModelAdapter,
)
from dilemma_zone.adapters.outbound.model_inference.traffic.onnx import (
    TrafficModelAdapter,
)
from dilemma_zone.adapters.outbound.speed._flexinet import FlexiNetSpeed
from dilemma_zone.adapters.outbound.speed.configured import UnavailableSpeed
from dilemma_zone.application.ports.common.dto import TimePoint
from dilemma_zone.settings import read_settings

CPU = "CPUExecutionProvider"


class TidlAdapterTests(unittest.TestCase):
    def setUp(self) -> None:
        stack = self.enterContext(ExitStack())
        self.root = Path(stack.enter_context(TemporaryDirectory()))
        self.context = AdapterContext(
            session_id="test",
            clock=ManualClock(TimePoint(clock_id="clock", ns=0)),
            config_dir=self.root,
            options={},
            resources=stack,
            model_id="speed",
        )
        self.ort = Mock()
        self.ort.get_available_providers.return_value = [TIDL_PROVIDER, CPU]
        self.session = self.ort.InferenceSession.return_value
        self.session.get_providers.return_value = [TIDL_PROVIDER, CPU]
        self.session.get_inputs.return_value = [Mock(shape=[1, 13, 1, 64, 64])]
        stack.enter_context(patch.dict(sys.modules, {"onnxruntime": self.ort}))

    def test_runtime_without_tidl_and_cpu_only_session_fail_at_startup(self) -> None:
        model = self.root / "model" / "speed.onnx"
        self.ort.get_available_providers.return_value = [CPU]
        with self.assertRaisesRegex(RuntimeError, TIDL_PROVIDER):
            create_session(self.context, model, "tidl")
        self.ort.InferenceSession.assert_not_called()
        self.ort.get_available_providers.return_value = [TIDL_PROVIDER, CPU]
        with self.assertRaisesRegex(FileNotFoundError, "artifacts"):
            create_session(self.context, model, "tidl")
        self.ort.InferenceSession.assert_not_called()
        folder = self.root / "artifacts"
        folder.mkdir()
        (folder / "subgraph_0_tidl_net.bin").touch()
        with self.assertRaisesRegex(FileNotFoundError, "TIDL I/O"):
            create_session(self.context, model, "tidl")
        (folder / "subgraph_0_tidl_io_1.bin").touch()
        self.session.get_providers.return_value = [CPU]
        with self.assertRaisesRegex(RuntimeError, CPU):
            create_session(self.context, model, "tidl")

    def test_default_and_overridden_artifact_paths_reach_ti_provider(self) -> None:
        for override in (False, True):
            with self.subTest(override=override):
                path = self.root / "bundle" / "model" / "test.onnx"
                folder = self.root / (
                    "board/compiled" if override else "bundle/artifacts"
                )
                folder.mkdir(parents=True)
                (folder / "subgraph_0_tidl_net.bin").touch()
                (folder / "subgraph_0_tidl_io_1.bin").touch()
                options = {"artifacts_folder": "board/compiled"} if override else {}
                with patch.dict(os.environ, TIDL_TOOLS_PATH="/ti/tools"):
                    create_session(replace(self.context, options=options), path, "tidl")
                self.ort.InferenceSession.assert_called_with(
                    str(path),
                    sess_options=self.ort.SessionOptions.return_value,
                    providers=[TIDL_PROVIDER, CPU],
                    provider_options=[
                        {
                            "artifacts_folder": str(folder),
                            "tidl_tools_path": "/ti/tools",
                        },
                        {},
                    ],
                )
                self.session.disable_fallback.assert_called_with()

    def test_packaged_artifacts_reject_the_wrong_onnx_graph(self) -> None:
        model = self.root / "model/speed.onnx"
        model.parent.mkdir()
        model.write_bytes(b"upstream graph")
        artifacts = self.root / "artifacts"
        artifacts.mkdir()
        (artifacts / "subgraph_0_tidl_net.bin").touch()
        (artifacts / "subgraph_0_tidl_io_1.bin").touch()
        (artifacts / "model.sha256").write_text(
            sha256(b"deployment graph").hexdigest() + "\n"
        )
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            create_session(self.context, model, "tidl")
        self.ort.InferenceSession.assert_not_called()
        model.write_bytes(b"deployment graph")
        self.assertIs(create_session(self.context, model, "tidl"), self.session)

    @unittest.skipUnless(
        find_spec("numpy") and find_spec("PIL"), "requires model dependencies"
    )
    def test_model_factories_can_be_swapped_independently_in_settings(self) -> None:
        settings = read_settings(
            Path(__file__).with_name("fixtures") / "simulation.toml"
        )
        paths = {}
        for role in ("traffic", "stopline", "speed"):
            compiled = self.root / role / "artifacts"
            compiled.mkdir(parents=True)
            (compiled / "subgraph_0_tidl_net.bin").touch()
            (compiled / "subgraph_0_tidl_io_1.bin").touch()
            paths[role] = self.root / role / "model" / f"{role}.onnx"
            paths[role].parent.mkdir()
            paths[role].touch()
        (self.root / "traffic/traffic_v2_onnx_utils.py").touch()
        (self.root / "stopline/stopline71621_onnx_utils.py").touch()
        selected = {}
        for role in paths:
            choices = available_adapters(role, config_dir=self.root)
            selected[role] = next(
                choice for choice in choices if choice.endswith("/tidl.py")
            )
        for speed, providers in (
            ("configured", [CPU]),
            (selected["speed"], [TIDL_PROVIDER, CPU]),
        ):
            with self.subTest(speed=speed):
                self.ort.InferenceSession.reset_mock()
                adapters = replace(
                    settings.adapters,
                    traffic=selected["traffic"],
                    stopline=selected["stopline"],
                    speed=speed,
                )
                bindings = build_adapters(
                    replace(
                        settings,
                        config_dir=self.root,
                        adapters=adapters,
                        model_paths=paths,
                    ),
                    resources=self.context.resources,
                )
                self.assertTrue(callable(bindings.speed.read_speed))
                self.assertIsInstance(bindings.speed.model, FlexiNetSpeed)
                self.assertIsInstance(bindings.models["traffic"], TrafficModelAdapter)
                self.assertIsInstance(bindings.models["stopline"], StopLineModelAdapter)
                self.assertEqual(
                    {
                        Path(c.args[0]).stem: c.kwargs["providers"]
                        for c in self.ort.InferenceSession.call_args_list
                    },
                    {
                        "traffic": [TIDL_PROVIDER, CPU],
                        "stopline": [TIDL_PROVIDER, CPU],
                        "speed": providers,
                    },
                )

    def test_empty_speed_model_preserves_sensor_mode_without_loading_tidl(self) -> None:
        factory = load_adapter_factory("speed", "tidl")
        self.assertIsInstance(
            factory(replace(self.context, model_id=None)), UnavailableSpeed
        )
        self.ort.get_available_providers.assert_not_called()
        self.ort.InferenceSession.assert_not_called()
