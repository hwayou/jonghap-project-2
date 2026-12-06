"""수집과 추론을 독립적으로 호출하거나 전체 데모를 순서대로 실행하는 진입점."""

from collections import deque
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from math import isfinite
from threading import Event
from time import monotonic

from dilemma_zone.application.driving_state import DrivingState
from dilemma_zone.application.ports.inbound import (
    CollectHardwarePort,
    DecideDilemmaZonePort,
    DeliverNotificationPort,
    EstimateVideoSpeedPort,
    InferModelsPort,
    OutputDrivingStatePort,
)
from dilemma_zone.application.state_store import DrivingStateStore


class DrivingRuntime:
    """각 유스케이스를 호출한다. 호출 주기는 실행 환경에서 정한다."""

    def __init__(
        self,
        *,
        store: DrivingStateStore,
        max_in_flight: int,
        collector: CollectHardwarePort,
        inferencer: InferModelsPort,
        decider: DecideDilemmaZonePort,
        notifier: DeliverNotificationPort,
        output: OutputDrivingStatePort,
        speed_estimation: EstimateVideoSpeedPort | None = None,
        configure_speed_worker: Callable[[], None] | None = None,
    ) -> None:
        self.store = store
        self.max_in_flight = max_in_flight
        self.collector = collector
        self.inferencer = inferencer
        self.decider = decider
        self.notifier = notifier
        self.output = output
        self.speed_estimation = speed_estimation
        self.configure_speed_worker = configure_speed_worker

    def collect_hardware(self) -> DrivingState:
        """모델 실행과 독립적으로 센서 입력을 한 번 수집한다."""
        return self.collector.collect()

    def infer_models(self) -> DrivingState:
        return self.inferencer.infer()

    def run_once(self) -> None:
        """수집, 추론, 판정, 알림, 출력을 차례로 한 번씩 실행한다."""
        self.collect_hardware()
        self.analyze_collected()

    def run(
        self,
        render: Callable[[DrivingState], None],
        *,
        frame_count: int | None,
        fps: float,
        sync: bool = False,
        stop: Event | None = None,
    ) -> int:
        """하드웨어 입력을 공유 상태에 게시하고 View에 불변 스냅샷을 전달한다."""
        if (
            (frame_count is not None and frame_count < 1)
            or not isfinite(fps)
            or fps <= 0
        ):
            raise ValueError("frame count and capture rate must be positive")
        finished = stop if stop is not None else Event()
        count = 0
        with ExitStack() as resources:
            analyze = None
            if sync:
                analyze = resources.enter_context(self.open_sync_analysis())
            else:
                resources.enter_context(self._frame_workers(render, finished))
            while (
                frame_count is None or count < frame_count
            ) and not finished.is_set():
                started = monotonic()
                try:
                    captures = self.collector.capture(
                        None if frame_count is None else frame_count - count
                    )
                except EOFError:
                    break
                for state in captures:
                    count += 1
                    if analyze is not None:
                        assert state.latest_frame is not None
                        self.collector.collect((state.latest_frame,))
                        analyze()
                        render(self.store.snapshot())
                    if finished.is_set():
                        break
                if frame_count is None or count < frame_count:
                    finished.wait(max(0.0, 1 / fps - (monotonic() - started)))
        return count

    @contextmanager
    def _frame_workers(
        self, render: Callable[[DrivingState], None], finished: Event
    ) -> Iterator[None]:
        initial_sequence = self.store.snapshot().frame_sequence

        def snapshots() -> Iterator[DrivingState]:
            sequence = initial_sequence
            while (state := self.store.wait_for_frame(sequence, finished)) is not None:
                sequence = state.frame_sequence
                yield state

        def display() -> None:
            for state in snapshots():
                render(state)

        def detect() -> None:
            self._detect_frames(snapshots())

        def estimate_speed() -> None:
            if self.configure_speed_worker is not None:
                self.configure_speed_worker()
            assert self.speed_estimation is not None
            for _ in snapshots():
                if self.speed_estimation.estimate_latest():
                    self.decide_and_output()

        def stop_on_failure(task: Future[None]) -> None:
            if task.exception() is not None:
                self.store.finish_capture(finished)

        jobs = [display, detect]
        if self.speed_estimation is not None:
            jobs.append(estimate_speed)
        with ThreadPoolExecutor(
            max_workers=len(jobs), thread_name_prefix="driving"
        ) as pool:
            tasks = []
            try:
                for job in jobs:
                    task = pool.submit(job)
                    task.add_done_callback(stop_on_failure)
                    tasks.append(task)
                yield
            finally:
                self.store.finish_capture(finished)
            for task in tasks:
                task.result()

    def _detect_frames(self, snapshots: Iterator[DrivingState]) -> None:
        pending: deque[Future[DrivingState]] = deque()
        with self.inferencer.open_workers(self.decide_and_output) as submit:
            for state in snapshots:
                assert state.latest_frame is not None
                self.collector.collect((state.latest_frame,))
                pending.append(submit())
                if len(pending) >= self.max_in_flight:
                    pending.popleft().result()
            for result in pending:
                result.result()

    def analyze_collected(self) -> None:
        """수집이 끝난 입력으로 인식·판정·알림·출력을 실행한다."""
        with self.open_sync_analysis() as analyze:
            analyze()

    @contextmanager
    def open_sync_analysis(self) -> Iterator[Callable[[], None]]:
        """워커를 열고 한 회차의 검출·속도 추정이 모두 끝난 뒤 판정한다."""
        with ExitStack() as resources:
            submit = resources.enter_context(self.inferencer.open_workers())
            speed = self.speed_estimation
            speed_worker = (
                resources.enter_context(
                    ThreadPoolExecutor(
                        max_workers=1,
                        thread_name_prefix="speed",
                        initializer=self.configure_speed_worker,
                    )
                )
                if speed is not None
                else None
            )

            def analyze() -> None:
                speed_result = None
                if speed is not None and speed_worker is not None:
                    speed_result = speed_worker.submit(speed.estimate_latest)
                submit().result()
                if speed_result is not None:
                    speed_result.result()
                self.decide_and_output()

            yield analyze

    def decide_and_output(self) -> None:
        self.decider.decide()
        self.notifier.deliver()
        self.output.output()
