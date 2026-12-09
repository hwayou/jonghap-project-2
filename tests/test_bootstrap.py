import io
import json
import unittest
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from dataclasses import fields, replace
from importlib.metadata import EntryPoint
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType
from unittest.mock import Mock, create_autospec, patch

from simulation_fixtures import (
    InjectedConditionCalculator,
    InjectedModel,
    MemoryOutput,
    SyntheticCamera,
)

from dilemma_zone.adapter_factory import build_adapters
from dilemma_zone.adapter_plugins import AdapterContext
from dilemma_zone.adapters.outbound.clock._replay import ReplayFrameClock
from dilemma_zone.adapters.outbound.deceleration.fixed import (
    REFERENCE_DECELERATION,
    FixedDecelerationAdapter,
)
from dilemma_zone.adapters.outbound.output.console import ConsoleOutput
from dilemma_zone.application.ports.camera.dto import RgbImage
from dilemma_zone.application.ports.common.dto import TimePoint
from dilemma_zone.application.ports.model_inference.dto import ModelInput, ModelResult
from dilemma_zone.application.ports.model_inference.port import ModelInferencePort
from dilemma_zone.application.ports.output.dto import OutputRequest
from dilemma_zone.application.ports.speed.port import ReadSpeedObservationPort
from dilemma_zone.bootstrap import build_application, run_application
from dilemma_zone.headless import main as headless_main
from dilemma_zone.settings import AdapterSettings, load_settings, read_settings

SIMULATION_CONFIG = Path(__file__).resolve().parent / "fixtures/simulation.toml"


class BootstrapTests(unittest.TestCase):
    def setUp(self) -> None:
        self.resources = ExitStack()
        self.addCleanup(self.resources.close)

    def test_cli_without_config_uses_the_default_config_path(self) -> None:
        with TemporaryDirectory() as directory:
            config = Path(directory) / "config.toml"
            config.write_text(SIMULATION_CONFIG.read_text())
            with patch("dilemma_zone.settings.DEFAULT_CONFIG_PATH", config):
                self.assertEqual(load_settings([]), read_settings(config))

    def test_board_cpu_quota_uses_selected_config_and_validates_range(self) -> None:
        template = SIMULATION_CONFIG.read_text().replace(
            "[application]", "[application]\ncpu_quota_percent = VALUE"
        )
        with TemporaryDirectory() as directory:
            config = Path(directory) / "board.toml"
            config.write_text(template.replace("VALUE", "60"))
            args = ["--config", str(config), "--frames", "1"]
            with (
                patch.dict("os.environ", {"DILEMMA_BOARD_RUN": "1", "_DILEMMA_CPU_SCOPE": ""}),
                patch("os.execvpe", side_effect=SystemExit(0)) as launch,
                self.assertRaises(SystemExit),
            ):
                headless_main(args)
            command = launch.call_args.args[1]
            self.assertIn("CPUQuota=60%", command)
            self.assertEqual(command[-len(args):], args)
            for value in ("0", "101", "true"):
                with self.subTest(value=value), self.assertRaises(ValueError):
                    config.write_text(template.replace("VALUE", value))
                    read_settings(config)

    def test_cli_stats_count_model_failures_even_if_last_state_is_repeated(
        self,
    ) -> None:
        original = InjectedModel.infer

        def infer(model: InjectedModel, request: ModelInput) -> ModelResult:
            if model.model_id == "traffic" and request.sequence == 2:
                raise OSError("camera inference failed")
            return original(model, request)

        states, frames = io.StringIO(), io.StringIO()
        with (
            patch.object(InjectedModel, "infer", infer),
            redirect_stdout(states),
            redirect_stderr(frames),
        ):
            self.assertEqual(
                headless_main(
                    [
                        "--config",
                        str(SIMULATION_CONFIG),
                        "--sync",
                        "--frames",
                        "3",
                        "--fps",
                        "1000",
                        "--stats",
                    ]
                ),
                0,
            )
        summary = json.loads(states.getvalue().splitlines()[-1])
        self.assertEqual(summary["event"], "run_stats")
        self.assertIsNone(summary["source_file_frames"])
        self.assertEqual(summary["captured_frames"], 3)
        self.assertEqual(summary["probe_skipped_frames"], 0)
        self.assertEqual(
            summary["models"]["traffic"], {"succeeded": 2, "failed": 1, "skipped": 0}
        )
        self.assertEqual(
            summary["models"]["stopline"], {"succeeded": 3, "failed": 0, "skipped": 0}
        )
        self.assertIsNone(summary["speed_windows"])
        self.assertGreaterEqual(summary["process_cpu_percent"], 0)

    def test_evidence_saves_speed_observations_and_identifies_runs(self) -> None:
        custom = SIMULATION_CONFIG.read_text().replace(
            'evidence = "simulation_fixtures:build_evidence"',
            'evidence = "dilemma_zone.adapters.outbound.evidence:JsonlEvidence"',
        )
        custom += '\n[adapter_options.evidence]\npath = "logs/observations.jsonl"\n'
        with TemporaryDirectory() as directory:
            config = Path(directory) / "config.toml"
            config.write_text(custom)
            settings = read_settings(config)
            for _ in range(2):
                with ExitStack() as resources, redirect_stdout(io.StringIO()):
                    adapters = build_adapters(settings, resources=resources)
                    run_application(build_application(adapters, settings))
            log_path = config.parent / "logs/observations.jsonl"
            rows = [json.loads(line) for line in log_path.read_text().splitlines()]

        collected = [row for row in rows if row["operation"] == "collect"]
        inferred = [row for row in rows if row["operation"] == "infer"]
        self.assertEqual(
            [row["speed"]["value"] for row in collected], [10.0, 10.0]
        )
        self.assertEqual(
            [row["run_id"] for row in collected], [row["run_id"] for row in inferred]
        )
        self.assertEqual(len({row["run_id"] for row in collected}), 2)
        self.assertEqual(
            [row["models"][0]["frame_id"] for row in inferred], ["frame-1", "frame-1"]
        )

    def test_simulation_configuration_builds_and_runs_one_shared_application(self) -> None:
        settings = read_settings(SIMULATION_CONFIG)
        app = build_application(build_adapters(settings, resources=self.resources), settings)
        output = io.StringIO()
        with redirect_stdout(output):
            run_application(app)
        record = json.loads(output.getvalue())
        self.assertEqual(record["judgement"], "stop")
        self.assertTrue(record["delivered"])
        self.assertEqual(len(app.store.snapshot().perception.results), 2)
        speed = app.store.snapshot().speed
        assert speed is not None
        self.assertEqual(speed.value, 10.0)
        decision = app.store.snapshot().decision
        assert decision is not None and decision.request is not None
        policy = decision.request.deceleration_policy
        self.assertEqual(policy.deceleration_mps2, 3.048)
        self.assertIn("chapter5.htm", policy.source)
        self.assertEqual(record["deceleration_policy"]["version"], policy.version)
        self.assertEqual(record["deceleration_policy"]["source"], policy.source)
        self.assertEqual(
            record["deceleration_policy"]["applicability"], policy.applicability
        )

    def test_legacy_imu_settings_do_not_open_an_imu_or_gate_inference(self) -> None:
        original = SIMULATION_CONFIG.read_text()
        custom = original.replace("[adapters]", '[adapters]\nimu = "missing_imu_driver"')
        custom = custom.replace("[application]", "[application]\nimu_enabled = true")
        with TemporaryDirectory() as directory:
            path = Path(directory) / "settings.toml"
            path.write_text(custom)
            settings = read_settings(path)
            adapters = build_adapters(settings, resources=self.resources)
            app = build_application(adapters, settings)
            with redirect_stdout(io.StringIO()):
                run_application(app)
            state = app.store.snapshot()
            self.assertFalse(hasattr(state.hardware, "latest_imu"))
            self.assertEqual(len(state.perception.results), 2)
            for model in adapters.models.values():
                assert isinstance(model, InjectedModel)
                self.assertEqual(len(model.calls), 1)
                self.assertFalse(hasattr(model.calls[0], "imu_samples"))

    def test_custom_toml_selects_memory_output_and_propagates_session(self) -> None:
        original = SIMULATION_CONFIG.read_text()
        custom = original.replace(
            'session_id = "test-session"', 'session_id = "configured-session"'
        )
        custom = custom.replace('output = "console"', 'output = "simulation_fixtures:build_output"')
        custom = custom.replace("max_frames = 8", "max_frames = 3")
        custom = custom.replace("[delivery]", "[delivery]\nrepeat_interval_ns = 100")
        with TemporaryDirectory() as directory:
            path = Path(directory) / "settings.toml"
            path.write_text(custom)
            settings = load_settings(["--config", str(path)])
        self.assertEqual(settings.buffer.max_frames, 3)
        self.assertEqual(settings.delivery.repeat_interval_ns, 100)
        adapters = build_adapters(settings, resources=self.resources)
        self.assertIsInstance(adapters.output, MemoryOutput)
        app = build_application(adapters, settings)
        output = io.StringIO()
        with redirect_stdout(output):
            run_application(app)
        self.assertEqual(output.getvalue(), "")
        self.assertEqual(app.store.snapshot().session_id, "configured-session")
        decision = app.store.snapshot().decision
        assert decision is not None
        self.assertEqual(decision.judgement, "stop")
        assert isinstance(adapters.output, MemoryOutput)
        self.assertEqual(len(adapters.output.requests), 1)

    def test_unknown_adapter_names_are_rejected_without_falling_back_to_test_adapters(
        self,
    ) -> None:
        settings = read_settings(SIMULATION_CONFIG)
        for field in fields(AdapterSettings):
            with self.subTest(role=field.name):
                selected = replace(settings.adapters, **{field.name: "unsupported"})
                with self.assertRaisesRegex(
                    ValueError, f"unsupported {field.name} adapter"
                ):
                    build_adapters(replace(settings, adapters=selected), resources=self.resources)

    def test_configuration_rejects_wrong_types_and_missing_sections(self) -> None:
        original = SIMULATION_CONFIG.read_text()
        changes = (
            ("max_frames = 8", "max_frames = true"),
            ("require_arrival_time = true", 'require_arrival_time = "yes"'),
            ("reaction_time_s = 1.0", 'reaction_time_s = "one"'),
            ("[adapters]", "[wrong_table]"),
        )
        with TemporaryDirectory() as directory:
            path = Path(directory) / "settings.toml"
            for old, new in changes:
                with self.subTest(setting=old):
                    path.write_text(original.replace(old, new))
                    with self.assertRaises((ValueError, KeyError)):
                        read_settings(path)

    def test_camera_file_path_replays_to_eof_without_camera_options(self) -> None:
        original = SIMULATION_CONFIG.read_text()
        custom = original.replace(
            'camera = "simulation_fixtures:build_camera"', 'camera = "fixtures/video/sample01.mp4"'
        )
        capture = Mock()
        capture.isOpened.return_value = True
        capture.get.return_value = 30.0
        frame_count = 65
        capture.read.side_effect = [(True, object())] * frame_count + [(False, None)]
        cv2 = Mock()
        cv2.VideoCapture.return_value = capture
        pool = self.enterContext(patch("dilemma_zone.adapters.outbound.camera.video_file.RgbFramePool"))
        pool.return_value.convert.return_value = RgbImage(
            data=bytes(18), width=3, height=2, encoding="rgb8"
        )
        states, frames = io.StringIO(), io.StringIO()

        with TemporaryDirectory() as directory:
            folder = Path(directory).resolve()
            config = folder / "config.toml"
            config.write_text(custom)
            sample = folder / "fixtures/video/sample01.mp4"
            sample.parent.mkdir(parents=True)
            sample.touch()
            with (
                patch(
                    "dilemma_zone.adapters.outbound.camera.video_file.import_module",
                    return_value=cv2,
                ),
                redirect_stdout(states),
                redirect_stderr(frames),
            ):
                self.assertEqual(
                    headless_main(["--config", str(config), "--sync", "--fps", "1000"]),
                    0,
                )
            cv2.VideoCapture.assert_called_once_with(str(sample))

        frame_records = [json.loads(line) for line in frames.getvalue().splitlines()]
        state_records = [json.loads(line) for line in states.getvalue().splitlines()]
        frame_ids = [f"frame-{i + 1}" for i in range(frame_count)]
        timestamps = [round(i * 1_000_000_000 / 30) for i in range(frame_count)]
        self.assertEqual([row["origin"] for row in frame_records], ["replay"] * frame_count)
        self.assertEqual(
            [row["clock_id"] for row in frame_records], ["video:test-session"] * frame_count
        )
        self.assertEqual(
            [row["captured_at_ns"] for row in frame_records], timestamps
        )
        self.assertEqual(
            [row["models"][0]["input_at_ns"] for row in state_records], timestamps
        )
        self.assertEqual(
            [row["frame_id"] for row in frame_records], frame_ids
        )
        self.assertEqual(
            [row["models"][0]["frame_id"] for row in state_records],
            frame_ids,
        )
        capture.release.assert_called_once_with()

    def test_live_sync_and_async_file_keep_configured_clock(self) -> None:
        settings = read_settings(SIMULATION_CONFIG)
        live = build_adapters(settings, resources=self.resources, sync=True)
        self.assertEqual(live.clock.now(), settings.clock)
        with patch("dilemma_zone.adapters.outbound.camera.video_file.VideoFileCamera"):
            replay = build_adapters(
                replace(
                    settings, adapters=replace(settings.adapters, camera="clip.mp4")
                ),
                resources=self.resources,
            )
        self.assertEqual(replay.clock.now(), settings.clock)
        self.assertNotIsInstance(replay.clock, ReplayFrameClock)

    def test_sync_file_time_advances_only_on_decoded_frames(self) -> None:
        settings = read_settings(SIMULATION_CONFIG)
        with TemporaryDirectory() as directory:
            video = Path(directory) / "clip.mp4"
            video.touch()
            cv2 = Mock()
            cap = cv2.VideoCapture.return_value
            cap.get.return_value = 30.0
            cap.read.side_effect = [(True, object())] * 31 + [(False, None)]
            pool = self.enterContext(patch("dilemma_zone.adapters.outbound.camera.video_file.RgbFramePool"))
            pool.return_value.convert.return_value = RgbImage(
                data=bytes(3), width=1, height=1, encoding="rgb8"
            )
            settings = replace(
                settings, adapters=replace(settings.adapters, camera=str(video))
            )
            with patch(
                "dilemma_zone.adapters.outbound.camera.video_file.import_module",
                return_value=cv2,
            ):
                adapters = build_adapters(settings, resources=self.resources, sync=True)
            for i in range(31):
                (frame,) = adapters.camera.read_frames()
                self.assertEqual(frame.meta.source_at, frame.meta.aligned_at)
                self.assertEqual(frame.meta.received_at, adapters.clock.now())
                self.assertEqual(adapters.clock.now().ns, round(i * 1e9 / 30))
            with self.assertRaises(EOFError):
                adapters.camera.read_frames()
            self.assertEqual(
                adapters.clock.now(),
                TimePoint(clock_id="video:test-session", ns=1_000_000_000),
            )

    def test_adapter_plugins_receive_local_options_and_registered_model_id(self) -> None:
        original = SIMULATION_CONFIG.read_text()
        custom = original.replace('camera = "simulation_fixtures:build_camera"', 'camera = "board"')
        custom = custom.replace('stopline = "simulation_fixtures:build_model"', 'model_2 = "stopline"')
        custom += '\n[adapter_options.model_2]\nweights = "models/local.onnx"\n'
        closed: list[str] = []

        def camera(context: AdapterContext) -> SyntheticCamera:
            self.assertIsNone(context.model_id)
            context.resources.callback(closed.append, "camera")
            return SyntheticCamera(context.clock, context.session_id)

        def stopline(context: AdapterContext) -> InjectedModel:
            self.assertEqual(context.model_id, "stopline")
            self.assertEqual(context.config_dir, path.parent.resolve())
            self.assertEqual(context.options, {"weights": "models/local.onnx"})
            context.resources.callback(closed.append, "stopline")
            model = baseline.models["stopline"]
            assert isinstance(model, InjectedModel)
            return model

        with TemporaryDirectory() as directory:
            path = Path(directory) / "app.local.toml"
            path.write_text(custom)
            baseline = build_adapters(read_settings(SIMULATION_CONFIG), resources=self.resources)
            with (
                patch("dilemma_zone.adapter_plugins.entry_points") as discover,
                ExitStack() as resources,
                redirect_stdout(io.StringIO()),
            ):
                factories = {"camera.board": camera, "model_2.stopline": stopline}

                def selected_entry_point(
                    *, group: str, name: str
                ) -> tuple[EntryPoint, ...]:
                    self.assertEqual(group, "dilemma_zone.adapters")
                    if name not in factories:
                        return ()
                    entry = create_autospec(EntryPoint, instance=True)
                    entry.load.return_value = factories[name]
                    return (entry,)

                discover.side_effect = selected_entry_point
                settings = read_settings(path)
                app = build_application(
                    build_adapters(settings, resources=resources), settings
                )
                run_application(app)
                self.assertEqual(len(app.store.snapshot().perception.results), 2)
        self.assertEqual(closed, ["stopline", "camera"])

    def test_module_factories_receive_model_paths_for_their_roles(self) -> None:
        original = SIMULATION_CONFIG.read_text()
        baseline = build_adapters(read_settings(SIMULATION_CONFIG), resources=self.resources)
        selected = original.replace(
            'speed = "simulation_fixtures:build_speed"', 'speed = "configured_adapters:build_speed"'
        )
        for role in ("traffic", "stopline"):
            selected = selected.replace(
                f'{role} = "simulation_fixtures:build_model"', f'{role} = "configured_adapters:build_model"'
            )
        selected = selected.replace(
            'output = "console"', 'output = "configured_adapters:build_output"'
        )
        selected += """
[models]
traffic = "models/traffic/model.onnx"
stopline = "models/stopline/model.onnx"
speed = ""

[adapter_options.speed]
sample_hz = 2
"""
        contexts: dict[str, AdapterContext] = {}

        def build_speed(context: AdapterContext) -> ReadSpeedObservationPort:
            contexts["speed"] = context
            assert isinstance(baseline.speed, ReadSpeedObservationPort)
            return baseline.speed

        def build_model(context: AdapterContext) -> ModelInferencePort:
            assert context.model_id is not None
            contexts[context.model_id] = context
            return baseline.models[context.model_id]

        module = ModuleType("configured_adapters")
        module.__dict__.update(
            build_speed=build_speed,
            build_model=build_model,
            build_output=lambda _: baseline.output,
        )
        with TemporaryDirectory() as directory:
            config = Path(directory).resolve() / "config.toml"
            config.write_text(selected)
            settings = read_settings(config)
            with (
                patch.dict("sys.modules", {module.__name__: module}),
                ExitStack() as resources,
                redirect_stdout(io.StringIO()),
            ):
                adapters = build_adapters(settings, resources=resources)
                app = build_application(adapters, settings)
                run_application(app)
                self.assertEqual(len(app.store.snapshot().perception.results), 2)
                self.assertIs(adapters.speed, baseline.speed)
                self.assertIs(adapters.output, baseline.output)

            for role in ("traffic", "stopline"):
                self.assertEqual(
                    contexts[role].options["model_path"],
                    str(config.parent / "models" / role / "model.onnx"),
                )
        self.assertEqual(contexts["speed"].options, {"sample_hz": 2})
        self.assertIsNone(contexts["speed"].model_id)

    def test_missing_configuration_file_reports_a_cli_error(self) -> None:
        error = io.StringIO()
        with TemporaryDirectory() as directory:
            with redirect_stderr(error), self.assertRaises(SystemExit) as raised:
                load_settings(["--config", str(Path(directory) / "missing.toml")])
        self.assertEqual(raised.exception.code, 2)
        self.assertIn("invalid configuration", error.getvalue())

    def test_separate_builds_do_not_share_mutable_application_or_adapter_state(
        self,
    ) -> None:
        settings = read_settings(SIMULATION_CONFIG)
        settings = replace(
            settings, adapters=replace(settings.adapters, output="simulation_fixtures:build_output")
        )
        first_adapters, second_adapters = (
            build_adapters(settings, resources=self.resources),
            build_adapters(settings, resources=self.resources),
        )
        first = build_application(first_adapters, settings)
        second = build_application(second_adapters, settings)
        run_application(first)
        self.assertEqual(second.store.snapshot().version, 0)
        self.assertIsNot(first_adapters.speed, second_adapters.speed)
        self.assertIsNot(
            first_adapters.models["traffic"], second_adapters.models["traffic"]
        )
        run_application(second)
        self.assertEqual(second.store.snapshot().perception.input_sequence, 1)

    def test_injected_algorithm_covers_all_four_cases(self) -> None:
        settings = read_settings(SIMULATION_CONFIG)
        adapters = build_adapters(settings, resources=self.resources)
        assert isinstance(adapters.algorithm, InjectedConditionCalculator)
        output = io.StringIO()
        with redirect_stdout(output):
            app = build_application(adapters, settings)
            for can_stop, can_pass in ((True, False), (False, True), (True, True), (False, False)):
                adapters.algorithm.can_stop = can_stop
                adapters.algorithm.can_pass = can_pass
                run_application(app)
        records = [json.loads(line) for line in output.getvalue().splitlines()]
        self.assertEqual(
            [r["judgement"] for r in records],
            ["stop", "go", "go", "neither"],
        )
        self.assertEqual(
            [(r["can_stop"], r["can_pass"]) for r in records],
            [(True, False), (False, True), (True, True), (False, False)],
        )

    def test_console_does_not_display_a_stale_decision_as_current(self) -> None:
        settings = read_settings(SIMULATION_CONFIG)
        settings = replace(
            settings, adapters=replace(settings.adapters, output="simulation_fixtures:build_output")
        )
        app = build_application(build_adapters(settings, resources=self.resources), settings)
        run_application(app)
        snapshot = app.store.snapshot()
        self.assertIsNotNone(snapshot.decision)
        output = io.StringIO()
        with redirect_stdout(output):
            ConsoleOutput().output(
                OutputRequest(
                    requested_at=settings.clock,
                    snapshot=snapshot,
                    current_decision=None,
                )
            )
        record = json.loads(output.getvalue())
        self.assertIsNone(record["judgement"])
        self.assertIsNone(record["can_stop"])
        self.assertIsNone(record["deceleration_policy"])

    def test_custom_deceleration_policy_is_selected_and_recorded(self) -> None:
        settings = read_settings(SIMULATION_CONFIG)
        policy = replace(
            REFERENCE_DECELERATION,
            version="calibrated-reference-v1",
            source="controlled braking calibration",
            applicability="calibrated vehicle and test surface",
            deceleration_mps2=2.5,
        )
        adapters = replace(
            build_adapters(settings, resources=self.resources), deceleration=FixedDecelerationAdapter(policy)
        )
        app = build_application(adapters, settings)
        with redirect_stdout(io.StringIO()):
            run_application(app)
        decision = app.store.snapshot().decision
        assert decision is not None and decision.request is not None
        self.assertEqual(decision.request.deceleration_policy, policy)

    def test_toml_rejects_deceleration_values_outside_the_adapter(self) -> None:
        original = SIMULATION_CONFIG.read_text()
        changes = (
            ("[parameters]", "[parameters]\ndeceleration_mps2 = 3.0"),
            ("[delivery]", "[deceleration_policy]\ndeceleration_mps2 = 3.0\n[delivery]"),
        )
        with TemporaryDirectory() as directory:
            path = Path(directory) / "policy.toml"
            for old, new in changes:
                with self.subTest(setting=new):
                    path.write_text(original.replace(old, new))
                    with self.assertRaises(ValueError):
                        read_settings(path)


if __name__ == "__main__":
    unittest.main()
