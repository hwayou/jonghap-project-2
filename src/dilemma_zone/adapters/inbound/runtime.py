"""수집과 추론을 독립적으로 호출하거나 전체 데모를 순서대로 실행하는 진입점."""

from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager

from dilemma_zone.application.driving_state import DrivingState
from dilemma_zone.application.ports.inbound import (
    CollectHardwarePort,
    DecideDilemmaZonePort,
    DeliverNotificationPort,
    EstimateVideoSpeedPort,
    InferModelsPort,
    OutputDrivingStatePort,
)


class DrivingRuntime:
    """각 유스케이스를 호출한다. 호출 주기는 실행 환경에서 정한다."""

    def __init__(
        self,
        *,
        collector: CollectHardwarePort,
        inferencer: InferModelsPort,
        decider: DecideDilemmaZonePort,
        notifier: DeliverNotificationPort,
        output: OutputDrivingStatePort,
        speed_estimation: EstimateVideoSpeedPort | None = None,
    ) -> None:
        self.collector = collector
        self.inferencer = inferencer
        self.decider = decider
        self.notifier = notifier
        self.output = output
        self.speed_estimation = speed_estimation

    def collect_hardware(self) -> DrivingState:
        """모델 실행과 독립적으로 센서 입력을 한 번 수집한다."""
        return self.collector.collect()

    def infer_models(self) -> DrivingState:
        return self.inferencer.infer()

    def run_once(self) -> None:
        """수집, 추론, 판정, 알림, 출력을 차례로 한 번씩 실행한다."""
        self.collect_hardware()
        self.analyze_collected()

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
                    ThreadPoolExecutor(max_workers=1, thread_name_prefix="speed")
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
