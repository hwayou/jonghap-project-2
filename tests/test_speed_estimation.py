import unittest
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier, Event, get_ident
from unittest.mock import patch

from simulation_fixtures import InjectedModel, ManualClock, MemoryOutput

from dilemma_zone.adapter_factory import build_adapters
from dilemma_zone.adapter_plugins import AdapterContext, load_adapter_factory
from dilemma_zone.adapters.outbound.speed.configured import UnavailableSpeed
from dilemma_zone.application.driving_state import DrivingState
from dilemma_zone.application.ports.camera.dto import CameraFrame
from dilemma_zone.application.ports.common.dto import Observation
from dilemma_zone.application.ports.speed.dto import (
    SpeedEstimationInput,
    SpeedWindowSpec,
)
from dilemma_zone.adapters.outbound.speed._window import WindowSpeedReader
from dilemma_zone.application.ports.speed.port import ReadSpeedObservationPort
from dilemma_zone.bootstrap import build_application
from dilemma_zone.settings import read_settings

CONFIG = Path(__file__).parent / "fixtures/simulation.toml"


class ExampleEstimator:
    window = SpeedWindowSpec(radius=1, period_ns=10)

    def __init__(self, context: AdapterContext) -> None:
        self.context = context
        self.clock = context.clock
        self.inputs: list[SpeedEstimationInput] = []
        self.fail = False

    def estimate_speed(self, request: SpeedEstimationInput) -> Observation[float]:
        self.inputs.append(request)
        if self.fail:
            raise OSError("speed model failed")
        meta = request.reference_frame.meta
        return Observation(
            value=0.0,
            meta=replace(meta, provider_id="video-speed", received_at=self.clock.now()),
        )


class SpeedEstimationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.resources = ExitStack()
        self.addCleanup(self.resources.close)
        sensor = read_settings(CONFIG)
        self.sensor = sensor
        self.video = replace(
            sensor,
            adapters=replace(
                sensor.adapters,
                speed=f"{__name__}:ExampleEstimator",
                output="simulation_fixtures:build_output",
            ),
            model_paths={"speed": Path("speed.onnx")},
        )

    def test_stats_count_ready_windows_even_when_replaced_before_inference(
        self,
    ) -> None:
        settings = replace(self.video, speed_inference_min_interval_ms=1)
        adapters = build_adapters(settings, resources=self.resources)
        runtime = build_application(adapters, settings).runtime
        reader = adapters.speed
        assert isinstance(reader, WindowSpeedReader)
        for _ in range(4):
            runtime.run_once()
            adapters.clock.advance(10)
        reader.model.fail = True
        adapters.clock.advance(1_000_000)
        # Three continuous samples form a new eligible window after the gap.
        for _ in range(3):
            runtime.run_once()
            adapters.clock.advance(10)
        self.assertEqual(reader.window_stats(), {"ready": 3, "succeeded": 1, "failed": 1, "skipped": 1})

    def test_same_reader_contract_regardless_of_model_path(self) -> None:
        for settings in (self.sensor, replace(self.sensor, model_paths=self.video.model_paths), self.video):
            adapters = build_adapters(settings, resources=self.resources)
            self.assertIsInstance(adapters.speed, ReadSpeedObservationPort)
            app = build_application(adapters, settings)
            self.assertIs(app.runtime.collector.vehicle_speed_reader, adapters.speed)
            app.runtime.run_once()

    def test_speed_limit_selects_latest_window_without_skipping_detectors(self) -> None:
        settings = replace(self.video, speed_inference_min_interval_ms=1000)
        with patch.object(ExampleEstimator, "window", SpeedWindowSpec(radius=1, period_ns=100_000_000)):
            adapters = build_adapters(settings, resources=self.resources)
        visual = adapters.speed.model
        assert isinstance(visual, ExampleEstimator) and isinstance(adapters.clock, ManualClock)
        app = build_application(adapters, settings)
        for index in range(16):
            visual.fail = index == 2  # a failed attempt also consumes its time slot
            app.runtime.run_once()
            adapters.clock.advance(100_000_000)
        self.assertEqual(
            [[f.meta.record_id for f in window.frames] for window in visual.inputs],
            [["frame-1", "frame-2", "frame-3"], ["frame-11", "frame-12", "frame-13"]],
        )
        for detector in adapters.models.values():
            self.assertEqual(len(detector.calls), 16)

    def test_speed_limit_config_accepts_zero_and_rejects_invalid_values(self) -> None:
        original = CONFIG.read_text()
        with TemporaryDirectory() as tmp:
            config = Path(tmp) / "config.toml"
            for raw in ("0", "10000", "-1", "true", "1.5"):
                with self.subTest(raw=raw):
                    config.write_text(original.replace(
                        "[application]", f"[application]\nspeed_inference_min_interval_ms = {raw}"
                    ))
                    if raw in ("0", "10000"):
                        self.assertEqual(read_settings(config).speed_inference_min_interval_ms, int(raw))
                    else:
                        with self.assertRaises(ValueError):
                            read_settings(config)

    def test_empty_speed_model_selects_sensor_without_constructing_inference(
        self,
    ) -> None:
        config = CONFIG.read_text().replace(
            "simulation_fixtures:build_speed",
            "dilemma_zone.adapters.outbound.speed:build_speed",
        )
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.toml"
            for models in ("", '\n[models]\nspeed = ""\n'):
                path.write_text(config + models)
                settings = read_settings(path)
                with patch(
                    "dilemma_zone.adapters.outbound.speed._flexinet.FlexiNetSpeed"
                ) as model:
                    adapters = build_adapters(settings, resources=self.resources)
                    app = build_application(adapters, settings)
                    app.runtime.collect_hardware()
                    self.assertNotIn("speed", settings.model_paths)
                    self.assertIsInstance(adapters.speed, UnavailableSpeed)
                    self.assertIsNone(adapters.frame_input)
                    self.assertIsNone(app.store.snapshot().speed)
                    model.assert_not_called()

    def test_only_speed_allows_an_empty_model_path(self) -> None:
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.toml"
            for field in ('traffic = ""', 'stopline = ""', "speed = false"):
                path.write_text(CONFIG.read_text() + "\n[models]\n" + field)
                with self.assertRaises(ValueError):
                    read_settings(path)

    def test_only_the_selected_factory_is_loaded(self) -> None:
        for settings in (self.sensor, self.video):
            with (
                self.subTest(adapter=settings.adapters.speed),
                patch(
                    "dilemma_zone.adapter_factory.load_adapter_factory",
                    wraps=load_adapter_factory,
                ) as load,
            ):
                adapters = build_adapters(settings, resources=self.resources)
                app = build_application(adapters, settings)
                roles = [call.args[0] for call in load.call_args_list]
                self.assertEqual(roles.count("speed"), 1)
                self.assertEqual(
                    adapters.frame_input is None, settings is self.sensor
                )
                if settings is self.video:
                    assert isinstance(adapters.speed.model, ExampleEstimator)
                    self.assertEqual(adapters.speed.model.context.model_id, "speed")
                    self.assertEqual(
                        adapters.speed.model.context.options["model_path"],
                        str(settings.config_dir / "speed.onnx"),
                    )

    def test_center_frame_result_survives_collection_and_other_model_writes(
        self,
    ) -> None:
        adapters = build_adapters(self.video, resources=self.resources)
        app = build_application(adapters, self.video)
        estimator = adapters.speed.model
        assert isinstance(estimator, ExampleEstimator) and isinstance(
            adapters.clock, ManualClock
        )
        for i in range(4):
            # Times 0, 5, 10, 20 relative to startup; only 0, 10, 20 are sampled.
            adapters.clock.advance((0, 5, 5, 10)[i])
            app.runtime.run_once()
        self.assertEqual(len(estimator.inputs), 1)
        self.assertEqual(
            [f.meta.record_id for f in estimator.inputs[0].frames],
            ["frame-1", "frame-3", "frame-4"],
        )
        state = app.store.snapshot()
        speed = state.speed
        assert speed is not None
        self.assertIs(speed, state.observations.speed)
        self.assertEqual(speed.value, 0.0)
        self.assertEqual(
            speed.meta.source_at, estimator.inputs[0].reference_frame.meta.source_at
        )
        self.assertGreater(speed.meta.received_at.ns, speed.meta.source_at.ns)
        app.runtime.run_once()
        self.assertIs(app.store.snapshot().speed, speed)
        self.assertEqual(len(estimator.inputs), 1)
        estimator.fail = True
        adapters.clock.advance(10)
        started, release = Event(), Event()
        def delayed_failure(request):
            started.set()
            self.assertTrue(release.wait(3))
            raise OSError("camera inference failed")
        with patch.object(estimator, "estimate_speed", side_effect=delayed_failure):
            before = app.runtime.collect_hardware()
            self.assertTrue(started.wait(3))
            release.set()
            adapters.frame_input.flush()
        after = app.store.snapshot()
        self.assertIs(after.hardware, before.hardware)
        self.assertIs(after.perception, before.perception)
        self.assertEqual(after.observation_version, before.observation_version + 1)
        self.assertIsNone(after.current_decision(adapters.clock.now()))
        failed = after.speed
        assert failed is not None
        self.assertIsNone(failed.value)
        self.assertEqual(failed.issues[0].code, "speed_estimation_failed")

    def test_old_camera_result_cannot_overwrite_a_new_source(self):
        entered, release = Event(), Event()
        next_entered, next_release = Event(), Event()
        with patch.object(ExampleEstimator, "window", SpeedWindowSpec(radius=0, period_ns=1)):
            bindings = build_adapters(self.video, resources=self.resources)
        reader = bindings.speed
        old = bindings.camera.read_frames()[0]
        new = replace(old, meta=replace(old.meta, provider_id="replacement-camera"))

        def delayed(window):
            if window.reference_frame is old:
                entered.set()
                self.assertTrue(release.wait(3))
            else:
                next_entered.set()
                self.assertTrue(next_release.wait(3))
            return ExampleEstimator.estimate_speed(reader.model, window)

        with patch.object(reader.model, "estimate_speed", side_effect=delayed):
            reader.offer(old)
            self.assertTrue(entered.wait(3))
            reader.offer(new)
            release.set()
            self.assertTrue(next_entered.wait(3))
            invalidated = reader.read_speed()
            self.assertEqual(invalidated.issues[0].code, "speed_source_changed")
            next_release.set()
            reader.flush()
        self.assertEqual(reader.read_speed().meta.provider_id, "video-speed")
        self.assertIsNone(reader.read_speed())

    def test_speed_worker_does_not_block_capture_or_output(self) -> None:
        settings = replace(
            self.video, adapters=replace(self.video.adapters, clock="monotonic")
        )
        with patch.object(ExampleEstimator, "window", SpeedWindowSpec(radius=0, period_ns=1)):
            adapters = build_adapters(settings, resources=self.resources)
        started, displayed = Event(), Event()
        camera = adapters.camera
        estimator = adapters.speed.model
        assert isinstance(estimator, ExampleEstimator)
        observed: list[int] = []

        def slow_speed(request: SpeedEstimationInput) -> Observation[float]:
            started.set()
            if not displayed.wait(3):
                raise TimeoutError("capture waited for the speed model")
            return ExampleEstimator.estimate_speed(estimator, request)

        class Camera:
            calls = 0

            def read_frames(self) -> tuple[CameraFrame, ...]:
                self.calls += 1
                if self.calls == 2 and not started.wait(3):
                    raise TimeoutError("speed worker did not start")
                return camera.read_frames()

        def render(state: DrivingState) -> None:
            observed.append(state.frame_sequence)
            if state.frame_sequence == 4:
                displayed.set()

        with patch.object(estimator, "estimate_speed", side_effect=slow_speed):
            app = build_application(replace(adapters, camera=Camera()), settings)
            count = app.runtime.run(render, frame_count=4, fps=120)
        self.assertEqual(count, 4)
        self.assertEqual(observed[-1], 4)
        self.assertEqual(
            [i.reference_frame.meta.record_id for i in estimator.inputs],
            ["frame-1", "frame-4"],
        )
        assert isinstance(adapters.output, MemoryOutput)
        last_speed = adapters.output.requests[-1].snapshot.observations.speed
        assert last_speed is not None
        self.assertEqual(last_speed.value, 0.0)

    def test_all_three_models_have_separate_workers(self) -> None:
        for sync in (False, True):
            with self.subTest(sync=sync):
                self._assert_three_workers(sync)

    def _assert_three_workers(self, sync: bool) -> None:
        with patch.object(ExampleEstimator, "window", SpeedWindowSpec(radius=0, period_ns=1)):
            adapters = build_adapters(self.video, resources=self.resources)
        estimator = adapters.speed.model
        assert isinstance(estimator, ExampleEstimator)
        ready = Barrier(3)
        threads: set[int] = set()

        def meet() -> None:
            ready.wait(3)
            threads.add(get_ident())

        def estimate(request: SpeedEstimationInput) -> Observation[float]:
            meet()
            return ExampleEstimator.estimate_speed(estimator, request)

        for model in adapters.models.values():
            assert isinstance(model, InjectedModel)
            model.on_infer = lambda _: meet()

        with patch.object(estimator, "estimate_speed", side_effect=estimate):
            app = build_application(adapters, self.video)
            app.runtime.run(lambda _: None, frame_count=1, fps=30, sync=sync)
        self.assertEqual(len(threads), 3)
