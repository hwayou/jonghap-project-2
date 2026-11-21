import unittest
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from threading import Event

from simulation_fixtures import InjectedModel, MemoryOutput

from dilemma_zone.adapter_factory import build_adapters
from dilemma_zone.adapters.inbound.streaming import run_frames
from dilemma_zone.application.ports.camera.dto import CameraFrame
from dilemma_zone.application.ports.model_inference.dto import ModelInput
from dilemma_zone.settings import read_settings


class StreamingTests(unittest.TestCase):
    def setUp(self) -> None:
        config = Path(__file__).resolve().parent / "fixtures/simulation.toml"
        settings = read_settings(config)
        self.settings = replace(
            settings,
            imu_enabled=False,
            adapters=replace(
                settings.adapters,
                clock="monotonic",
                output="simulation_fixtures:build_output",
                evidence="none",
            ),
        )
        resources = ExitStack()
        self.addCleanup(resources.close)
        self.adapters = build_adapters(self.settings, resources=resources)
        model = self.adapters.models["traffic"]
        assert isinstance(model, InjectedModel)
        self.model = model

    def test_single_in_flight_slot_resumes_with_latest_frame(self) -> None:
        inference_started, output_finished = Event(), Event()
        displayed: list[int] = []
        source = self.adapters.camera
        model = self.model

        def pause_first_inference(model_input: ModelInput) -> None:
            if model_input.sequence == 1:
                inference_started.set()
                if not output_finished.wait(3):
                    raise TimeoutError("video output waited for inference")

        class GatedCamera:
            read_count = 0

            def read_frames(self) -> tuple[CameraFrame, ...]:
                self.read_count += 1
                if self.read_count == 2 and not inference_started.wait(3):
                    raise TimeoutError("the first inference did not start")
                return source.read_frames()

        class Sink:
            def write_frame(self, sequence: int, frame: CameraFrame) -> None:
                displayed.append(sequence)
                if sequence == 6:
                    if len(model.calls) != 1:
                        raise AssertionError("the first inference should be blocked")
                    output_finished.set()

        model.on_infer = pause_first_inference
        self.assertEqual(
            run_frames(
                replace(self.adapters, camera=GatedCamera()),
                replace(
                    self.settings, buffer=replace(self.settings.buffer, max_in_flight=1)
                ),
                Sink(),
                frame_count=6,
                fps=120,
            ),
            6,
        )
        self.assertEqual(displayed[-1], 6)
        self.assertEqual(
            [call.frame.meta.record_id for call in model.calls], ["frame-1", "frame-6"]
        )

    def test_stopline_can_process_next_frame_while_traffic_is_busy(self) -> None:
        traffic_started, stopline_advanced = Event(), Event()
        camera = self.adapters.camera
        stopline = self.adapters.models["stopline"]
        assert isinstance(stopline, InjectedModel)

        def wait_on_first(request: ModelInput) -> None:
            if request.sequence == 1:
                traffic_started.set()
                if not stopline_advanced.wait(3):
                    raise TimeoutError("traffic blocked stopline inference")

        def observe_stopline(request: ModelInput) -> None:
            if request.sequence == 2:
                stopline_advanced.set()

        class GatedCamera:
            count = 0

            def read_frames(self) -> tuple[CameraFrame, ...]:
                self.count += 1
                if self.count == 2 and not traffic_started.wait(3):
                    raise TimeoutError("traffic did not start")
                return camera.read_frames()

        class Sink:
            def write_frame(self, sequence: int, frame: CameraFrame) -> None:
                pass

        self.model.on_infer = wait_on_first
        stopline.on_infer = observe_stopline
        run_frames(
            replace(self.adapters, camera=GatedCamera()),
            self.settings,
            Sink(),
            frame_count=2,
            fps=120,
        )
        assert isinstance(self.adapters.output, MemoryOutput)
        published = [req.snapshot.perception for req in self.adapters.output.requests]
        self.assertEqual(
            [[r.frame_id for r in p.results] for p in published],
            [["frame-1", "frame-1"], ["frame-2", "frame-2"]],
        )
        self.assertTrue(all(not p.issues for p in published))

    def test_sync_finishes_inference_before_each_ordered_output(self) -> None:
        displayed: list[tuple[int, str, str]] = []
        model = self.model

        class Sink:
            def write_frame(self, sequence: int, frame: CameraFrame) -> None:
                displayed.append(
                    (sequence, frame.meta.record_id, model.calls[-1].frame.meta.record_id)
                )

        run_frames(
            self.adapters, self.settings, Sink(), frame_count=3, fps=120, sync=True
        )
        self.assertEqual(
            displayed, [(index, f"frame-{index}", f"frame-{index}") for index in range(1, 4)]
        )
