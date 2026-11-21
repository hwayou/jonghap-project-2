import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType
from typing import TypedDict
from unittest.mock import patch

from dilemma_zone.adapter_plugins import AdapterContext
from dilemma_zone.application.ports.camera.dto import CameraFrame
from dilemma_zone.application.ports.common.dto import TimePoint
from dilemma_zone.application.ports.model_inference.dto import (
    ModelInput,
    ModelResult,
    PerceptionObservations,
    SignalDetection,
    StopLineResult,
    TrafficResult,
)
from dilemma_zone.headless import main


class _ResultFields(TypedDict):
    model_id: str
    model_version: str
    input_sequence: int
    frame_id: str
    input_at: TimePoint
    observations: PerceptionObservations


class AdapterHandoffTests(unittest.TestCase):
    def test_external_model_results_reach_evidence_and_video_sink(self) -> None:
        frames: list[tuple[int, str]] = []
        closed: list[str] = []

        class Model:
            def __init__(self, model_id: str) -> None:
                self.model_id = model_id

            def infer(self, request: ModelInput) -> ModelResult:
                meta = request.frame.meta
                fields: _ResultFields = {
                    "model_id": self.model_id,
                    "model_version": "contract-test-v1",
                    "input_sequence": request.sequence,
                    "frame_id": meta.record_id,
                    "input_at": meta.aligned_at or meta.source_at,
                    "observations": PerceptionObservations(),
                }
                if self.model_id == "traffic":
                    return TrafficResult(
                        **fields,
                        detections=(
                            SignalDetection(label="red", score=0.9, box_xyxy=(0, 0, 1, 1)),
                        ),
                    )
                return StopLineResult(**fields, mask=b"\0\x01\x01\x02", width=2, height=2)

        class Sink:
            def write_frame(self, sequence: int, frame: CameraFrame) -> None:
                frames.append((sequence, frame.meta.record_id))

        def build_model(context: AdapterContext) -> Model:
            assert context.model_id is not None
            return Model(context.model_id)

        def build_sink(context: AdapterContext) -> Sink:
            self.assertEqual(context.options["device"], "test-display")
            context.resources.callback(closed.append, "display")
            return Sink()

        plugin = ModuleType("handoff_test_adapters")
        plugin.__dict__.update(build_model=build_model, build_sink=build_sink)
        fixture = Path(__file__).resolve().parent / "fixtures/simulation.toml"
        config = fixture.read_text().replace(
            "simulation_fixtures:build_model", "handoff_test_adapters:build_model"
        )
        config = config.replace(
            "[adapters]", '[adapters]\nvideo_output = "handoff_test_adapters:build_sink"'
        ).replace(
            "simulation_fixtures:build_evidence",
            "dilemma_zone.adapters.outbound.evidence:JsonlEvidence",
        )
        config += '\n[adapter_options.video_output]\ndevice = "test-display"\n'
        config += '\n[adapter_options.evidence]\npath = "observations.jsonl"\n'

        with TemporaryDirectory() as directory:
            path = Path(directory) / "config.toml"
            path.write_text(config)
            with (
                patch.dict("sys.modules", {plugin.__name__: plugin}),
                redirect_stdout(io.StringIO()),
                redirect_stderr(io.StringIO()),
            ):
                self.assertEqual(main(["--config", str(path), "--sync", "--frames", "2"]), 0)
            log = path.parent / "observations.jsonl"
            records = [json.loads(line) for line in log.read_text().splitlines()]

        inferred = [record for record in records if record["operation"] == "infer"]
        self.assertEqual(frames, [(1, "frame-1"), (2, "frame-2")])
        self.assertEqual(closed, ["display"])
        self.assertEqual([row["models"][0]["frame_id"] for row in inferred], ["frame-1", "frame-2"])
        for record in inferred:
            traffic, stopline = record["models"]
            self.assertEqual(traffic["detections"][0]["label"], "red")
            self.assertEqual(stopline["mask"]["stopline_pixels"], 2)
            self.assertEqual(stopline["mask"]["crosswalk_pixels"], 1)
