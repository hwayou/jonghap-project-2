"""디스플레이 없이 원본 픽셀과 프레임 시각을 검증한다."""

import json
from pathlib import Path
from time import monotonic_ns
from typing import TextIO

from dilemma_zone.application.driving_state import DrivingState
from dilemma_zone.application.ports.camera.dto import CameraFrame
from dilemma_zone.application.ports.video_output.port import VideoSink


class FrameProbe:
    def __init__(
        self,
        log: TextIO,
        snapshots: Path | None = None,
        *,
        sink: VideoSink | None = None,
        quiet: bool = False,
    ) -> None:
        self.log = log
        self.snapshots = snapshots
        self.frames_reported = 0
        self.quiet = quiet
        self._write = self._log_frame if sink is None else sink.write_frame
        if snapshots is not None:
            snapshots.mkdir(parents=True, exist_ok=False)

    def render(self, state: DrivingState) -> None:
        frame = state.latest_frame
        if frame is None:
            return
        self.write_frame(state.frame_sequence, frame)

    def write_frame(self, sequence: int, frame: CameraFrame) -> None:
        if not self.quiet:
            self._write(sequence, frame)
        self.frames_reported += 1

    def _log_frame(self, sequence: int, frame: CameraFrame) -> None:
        rgb = frame.rgb
        snapshot = None
        if self.snapshots is not None:
            if rgb.encoding != "rgb8":
                raise ValueError("PPM snapshots require packed rgb8 frames")
            snapshot = self.snapshots / f"frame-{sequence:06d}.ppm"
            header = f"P6\n{rgb.width} {rgb.height}\n255\n".encode("ascii")
            with snapshot.open("xb") as output:
                output.write(header)
                output.write(rgb.data)

        captured = frame.meta.aligned_at or frame.meta.source_at
        print(
            json.dumps(
                {
                    "event": "frame",
                    "sequence": sequence,
                    "frame_id": frame.meta.record_id,
                    "origin": frame.meta.origin,
                    "clock_id": captured.clock_id,
                    "captured_at_ns": captured.ns,
                    "output_monotonic_ns": monotonic_ns(),
                    "width": rgb.width,
                    "height": rgb.height,
                    "encoding": rgb.encoding,
                    "snapshot": str(snapshot) if snapshot else None,
                }
            ),
            file=self.log,
            flush=True,
        )
