"""수집과 추론을 독립적으로 호출하거나 전체 데모를 순서대로 실행하는 진입점."""

from dilemma_zone.application.driving_state import DrivingState
from dilemma_zone.application.ports.inbound import (
    CollectHardwarePort,
    DecideDilemmaZonePort,
    DeliverNotificationPort,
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
    ) -> None:
        self.collector = collector
        self.inferencer = inferencer
        self.decider = decider
        self.notifier = notifier
        self.output = output

    def collect_hardware(self) -> DrivingState:
        """모델 실행과 독립적으로 센서 입력을 한 번 수집한다."""
        return self.collector.collect()

    def infer_models(self) -> DrivingState:
        return self.inferencer.infer()

    def run_once(self) -> None:
        """수집, 추론, 판정, 알림, 출력을 차례로 한 번씩 실행한다."""
        self.collect_hardware()
        self.infer_models()
        self.decider.decide()
        self.notifier.deliver()
        self.output.output()
