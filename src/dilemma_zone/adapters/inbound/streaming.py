"""캡처 프레임을 출력 작업자와 앱 코어에 전달하는 실행부."""

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from threading import Condition, Event
from time import monotonic
from typing import Protocol

from dilemma_zone.adapter_factory import AdapterBindings
from dilemma_zone.application.ports.camera.dto import CameraFrame
from dilemma_zone.application.ports.camera.port import ReadCameraFramesPort
from dilemma_zone.bootstrap import build_application
from dilemma_zone.settings import Settings


class VideoSink(Protocol):
    """출력 순번과 앱 시계에 맞춘 원본 영상 프레임을 받는다."""

    def write_frame(self, sequence: int, frame: CameraFrame) -> None: ...


class _LatestFrame:
    def __init__(self) -> None:
        self.changed = Condition()
        self.latest: tuple[int, CameraFrame] | None = None
        self.finished = False

    def publish(self, sequence: int, frame: CameraFrame) -> None:
        with self.changed:
            self.latest = sequence, frame
            self.changed.notify_all()

    def after(self, sequence: int) -> tuple[int, CameraFrame] | None:
        with self.changed:
            while self.latest is None or self.latest[0] <= sequence:
                if self.finished:
                    return None
                self.changed.wait()
            return self.latest

    def finish(self) -> None:
        with self.changed:
            self.finished = True
            self.changed.notify_all()


def _capture(
    camera: ReadCameraFramesPort,
    publish: Callable[[int, CameraFrame], None],
    stop: Event,
    *,
    frame_count: int,
    fps: float,
) -> int:
    count = 0
    while not stop.is_set() and count < frame_count:
        started = monotonic()
        try:
            frames = camera.read_frames()
        except EOFError:
            break
        for frame in frames:
            if stop.is_set() or count == frame_count:
                break
            count += 1
            publish(count, frame)
        if count < frame_count:
            stop.wait(max(0.0, 1 / fps - (monotonic() - started)))
    return count


def run_frames(
    adapters: AdapterBindings,
    settings: Settings,
    sink: VideoSink,
    *,
    frame_count: int,
    fps: float,
    sync: bool = False,
) -> int:
    app = build_application(adapters, settings)
    speed = app.runtime.speed_estimation
    stop = Event()

    def analyze(_sequence: int, frame: CameraFrame) -> None:
        app.runtime.collector.collect((frame,))
        app.runtime.analyze_collected()

    if sync:

        def analyze_and_output(sequence: int, frame: CameraFrame) -> None:
            if speed is not None:
                speed.offer(frame)
                speed.estimate_latest()
            analyze(sequence, frame)
            sink.write_frame(sequence, frame)

        return _capture(
            adapters.camera, analyze_and_output, stop, frame_count=frame_count, fps=fps
        )

    latest = _LatestFrame()

    def publish(sequence: int, frame: CameraFrame) -> None:
        if speed is not None:
            speed.offer(frame)
        latest.publish(sequence, frame)

    def consume(handle: Callable[[int, CameraFrame], None]) -> None:
        sequence = 0
        try:
            while not stop.is_set():
                item = latest.after(sequence)
                if item is None or stop.is_set():
                    return
                sequence, frame = item
                handle(sequence, frame)
        except BaseException:
            stop.set()
            latest.finish()
            raise

    with ThreadPoolExecutor(
        max_workers=3 if speed else 2, thread_name_prefix="driving"
    ) as workers:
        inference = workers.submit(consume, analyze)
        output = workers.submit(consume, sink.write_frame)
        speed_worker = None
        if speed is not None:

            def estimate(_sequence: int, _frame: CameraFrame) -> None:
                if speed.estimate_latest():
                    app.runtime.decide_and_output()

            speed_worker = workers.submit(consume, estimate)
        try:
            count = _capture(
                adapters.camera, publish, stop, frame_count=frame_count, fps=fps
            )
        except BaseException:
            stop.set()
            raise
        finally:
            latest.finish()
        output.result()
        inference.result()
        if speed_worker is not None:
            speed_worker.result()
    return count
