"""Compare single-batch replay with preparing one future ROI tensor pair."""

import argparse
import csv
import json
import sys
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from statistics import median
from time import monotonic_ns, process_time
from unittest.mock import patch

import numpy as np

from dilemma_zone.adapter_factory import build_adapters, build_video_output
from dilemma_zone.adapters.outbound.common.onnx_bundle import rgb_array
from dilemma_zone.adapters.outbound.model_inference.stopline._pixels import StopLineProcessor
from dilemma_zone.application.ports.camera.dto import CameraFrame
from dilemma_zone.application.ports.model_inference.dto import ModelInput, ModelResult
from dilemma_zone.application.run_stats import RunStats
from dilemma_zone.bootstrap import build_application
from dilemma_zone.settings import read_settings


@dataclass
class PreparedModel:
    frame: CameraFrame
    call: Callable[[ModelInput], ModelResult]

    def infer(self, request):
        if request.frame is not self.frame:
            raise ValueError("prepared tensor and inference frame differ")
        return self.call(request)


def detect_ahead(runtime, models, snapshots):
    traffic, stopline = models["traffic"], models["stopline"]
    service = runtime.inferencer
    processors = [None, None]
    previous = None
    with (
        patch.dict(service.models),
        ThreadPoolExecutor(max_workers=1, thread_name_prefix="prepare-traffic") as prep,
        service.open_workers(runtime.decide_and_output) as submit,
    ):
        for index, state in enumerate(snapshots):
            frame = state.latest_frame
            # Only pixel preparation uses this request. Inference gets the actual
            # sequence, speed and metadata from the normal application buffer.
            pixels = ModelInput(sequence=state.frame_sequence, frame=frame)
            ready = prep.submit(traffic._prepare_input, pixels)
            slot = index % 2
            size = frame.rgb.width, frame.rgb.height
            processor = processors[slot]
            if processor is None or processor.frame_size != size:
                processor = processors[slot] = StopLineProcessor(stopline._helper, size)
            stop_tensor = processor.input_tensor(rgb_array(pixels))
            traffic_tensor, scale = ready.result()

            # Drain the entire previous batch before dispatch, including on EOF.
            # The slot being filled above is separate from the slot in use.
            if previous is not None:
                previous.result()
            service.models["traffic"] = PreparedModel(
                frame, partial(traffic.infer_prepared, tensor=traffic_tensor, scale=scale)
            )
            service.models["stopline"] = PreparedModel(
                frame, partial(stopline.infer_prepared, processor=processor, tensor=stop_tensor)
            )
            runtime.collector.collect((frame,))
            previous = submit()
        if previous is not None:
            previous.result()


def run(args):
    if args.backend == "onnx":
        import onnxruntime

        onnxruntime.disable_telemetry_events()
    settings = read_settings(args.config)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    selected = {
        role: f"dilemma_zone.adapters.outbound.model_inference.{role}.{args.backend}:build"
        for role in ("traffic", "stopline")
    }
    settings = replace(
        settings,
        adapters=replace(settings.adapters, evidence="jsonl", speed="onnx", **selected),
        logging=replace(settings.logging, enabled=True, road_test=False, path=None),
        buffer=replace(settings.buffer, max_in_flight=1),
        model_paths={k: v for k, v in settings.model_paths.items() if k != "speed"},
        adapter_options={**settings.adapter_options, "evidence": {"path": str(output / "evidence.jsonl")}},
    )
    rows = []
    with ExitStack() as stack:
        adapters = build_adapters(settings, resources=stack)
        models = adapters.models
        stats = RunStats(models)
        app = build_application(adapters, settings, stats=stats)
        probe = build_video_output(settings, adapters.clock, stack, log=sys.stderr)
        if args.mode == "ahead":
            detector = partial(detect_ahead, app.runtime, models)
            stack.enter_context(patch.object(app.runtime, "_detect_frames", detector))
        publish = app.store.publish_perception

        def timed_publish(observations, results, sequence, issues, *, input_frame=None):
            committed = publish(observations, results, sequence, issues, input_frame=input_frame)
            published = monotonic_ns()
            if not committed or {r.model_id for r in results} != set(models):
                raise RuntimeError(f"incomplete batch {sequence}: {issues}")
            a, b = results
            if (a.frame_id, a.input_at) != (b.frame_id, b.input_at):
                raise RuntimeError("models published different frames")
            row = dict(
                sequence=sequence, frame=a.frame_id, received_ns=a.input_at.ns, published_ns=published
            )
            if args.backend == "tidl":
                for role, model in models.items():
                    trace = model._session.get_TI_benchmark_data()
                    row[f"{role}_start_ns"] = trace["ts:run_start"]
                    row[f"{role}_end_ns"] = trace["ts:run_end"]
            rows.append(row)
            return committed

        stack.enter_context(patch.object(app.store, "publish_perception", timed_publish))
        start = monotonic_ns()
        cpu = process_time()
        captured = app.runtime.run(probe.render, frame_count=args.frames, fps=args.fps)
        elapsed = (monotonic_ns() - start) / 1e9
        cpu_percent = 100 * (process_time() - cpu) / elapsed
        expected = adapters.camera.reported_frame_count
        if args.frames is not None and expected is not None:
            expected = min(args.frames, expected)
        if expected != captured or not rows or any(
            count.succeeded != len(rows) or count.failed for count in stats.models.values()
        ):
            raise RuntimeError(f"incomplete run: {captured}/{expected} captured, {len(rows)} batches")
    with (output / "batches.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    latencies = [(r["published_ns"] - r["received_ns"]) / 1e6 for r in rows]
    report = dict(
        mode=args.mode,
        backend=args.backend,
        camera=settings.adapters.camera,
        traffic_options=settings.adapter_options.get("traffic", {}),
        fps_requested=args.fps,
        frames=captured,
        batches=len(rows),
        elapsed_s=elapsed,
        model_fps=len(rows) / elapsed,
        process_cpu_percent=cpu_percent,
        receive_to_publish_p95_ms=float(np.percentile(latencies, 95)),
    )
    if args.backend == "tidl" and len(rows) > 1:
        gaps = []
        for previous, current in zip(rows, rows[1:]):
            end = max(previous["traffic_end_ns"], previous["stopline_end_ns"])
            start = min(current["traffic_start_ns"], current["stopline_start_ns"])
            gaps.append((start - end) / 1e6)
        if min(gaps) < 0:
            raise RuntimeError("TIDL batches overlapped")
        report["median_tidl_gap_ms"] = median(gaps)
    serialized = json.dumps(report, indent=2)
    (output / "summary.json").write_text(serialized + "\n")
    print(serialized)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("baseline", "ahead"))
    parser.add_argument("--config", type=Path, default=Path("configs/desktop.toml"))
    parser.add_argument("--backend", choices=("tidl", "onnx"), default="tidl")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--frames", type=int)
    parser.add_argument("--fps", type=float, default=15)
    run(parser.parse_args())
