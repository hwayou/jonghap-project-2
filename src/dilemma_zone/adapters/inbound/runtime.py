"""수집·추론의 독립 진입점과 전체 흐름의 순차 데모를 제공하는 구동 어댑터."""

from dilemma_zone.application.contracts import DrivingState
from dilemma_zone.application.ports.inbound import (
    CollectHardwarePort,
    DeliverNotificationPort,
    EvaluateDrivingStatePort,
    InferModelsPort,
    OutputDrivingStatePort,
)


class DrivingRuntime:
    """수집·추론·판정·알림·출력 유스케이스를 호출한다.

    호출 주기와 스케줄링은 실행 환경에서 정한다.

    Attributes:

        [실행 진입점]
        collector:  하드웨어 수집 유스케이스
        inferencer: 모델 추론 유스케이스
        evaluator:  주행상태 판정 유스케이스
        notifier:   알림 전달 유스케이스
        output:     주행상태 출력 유스케이스
    """

    def __init__(
        self,
        *,
        collector: CollectHardwarePort,
        inferencer: InferModelsPort,
        evaluator: EvaluateDrivingStatePort,
        notifier: DeliverNotificationPort,
        output: OutputDrivingStatePort,
    ) -> None:
        self.collector = collector
        self.inferencer = inferencer
        self.evaluator = evaluator
        self.notifier = notifier
        self.output = output

    def collect_hardware(self) -> DrivingState:
        """Schedule independently from model execution in the actual runtime."""
        return self.collector.collect()

    def infer_models(self) -> DrivingState:
        return self.inferencer.infer()

    def run_once(self) -> None:
        """Deterministic demo cycle; actual scheduling uses the separate entry points."""
        self.collect_hardware()
        self.infer_models()
        self.evaluator.evaluate()
        self.notifier.deliver()
        self.output.output()
