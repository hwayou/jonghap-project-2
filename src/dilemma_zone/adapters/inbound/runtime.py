"""인바운드 포트로 수집·판정·알림·출력을 순서대로 실행하는 구동 어댑터."""

from dilemma_zone.application.ports.inbound import (
    CollectDrivingStatePort,
    DeliverNotificationPort,
    EvaluateDrivingStatePort,
    OutputDrivingStatePort,
)


class DrivingRuntime:
    """한 번의 처리 흐름을 실행한다. 호출 주기와 스케줄링은 실행 환경에서 정한다."""

    def __init__(
        self,
        *,
        collector: CollectDrivingStatePort,
        evaluator: EvaluateDrivingStatePort,
        notifier: DeliverNotificationPort,
        output: OutputDrivingStatePort,
    ) -> None:
        self.collector = collector
        self.evaluator = evaluator
        self.notifier = notifier
        self.output = output

    def run_once(self) -> None:
        self.collector.collect()
        self.evaluator.evaluate()
        self.notifier.deliver()
        self.output.output()
