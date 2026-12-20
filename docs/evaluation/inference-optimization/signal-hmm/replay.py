"""Replay recorded traffic boxes, with and without a single artificial green observation."""
import csv
import json
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

from dilemma_zone.adapters.outbound.model_inference.traffic._target import SignalTargetTracker
from dilemma_zone.application.ports.common.dto import ObservationMeta, TimePoint
from dilemma_zone.application.ports.model_inference.dto import SignalDetection
from dilemma_zone.settings import SignalTargetSettings

source = Path(__file__).with_name("roi-baseline.jsonl")
writer = csv.writer(sys.stdout, lineterminator="\n")
writer.writerow(("case", "frame", "target_raw", "target_score", "filter_color", "posterior", "yellow_event"))
for inject in (False, True):
    tracker = SignalTargetTracker(SignalTargetSettings(), replay_yellow_duration_s=3)
    for line in source.read_text().splitlines():
        row = json.loads(line)
        at = TimePoint(clock_id="board", ns=row["aligned_ns"])
        meta = ObservationMeta(session_id="sample01", provider_id="video-file", origin="replay",
                               configuration_id="sample01", calibration_id="replay", record_id=row["frame"],
                               source_at=TimePoint(clock_id="video", ns=row["video_ns"]),
                               received_at=at, aligned_at=at)
        request = SimpleNamespace(sequence=row["sequence"], frame=SimpleNamespace(
            meta=meta, rgb=SimpleNamespace(width=1440, height=810)))
        boxes = tuple(SignalDetection(**b) for b in row["detections"])
        if inject and meta.record_id == "frame-145":
            boxes = tuple(replace(b, label="green", score=0.99) if b.label == "yellow" else b for b in boxes)
        signal = tracker.observe(request, boxes).signal
        idx = tracker.target_index
        writer.writerow(("injected" if inject else "original", meta.record_id,
                         boxes[idx].label if idx is not None else "", boxes[idx].score if idx is not None else "",
                         signal.value.color.value if signal.value else "", signal.meta.confidence,
                         signal.value.yellow_event_id if signal.value else ""))
