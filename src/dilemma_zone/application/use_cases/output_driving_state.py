from uuid import uuid4

from dilemma_zone.application.ports.clock.port import ClockPort
from dilemma_zone.application.ports.common.dto import DeliveryReceipt, Issue
from dilemma_zone.application.ports.evidence.dto import EvidenceRecord
from dilemma_zone.application.ports.evidence.port import EvidencePort
from dilemma_zone.application.ports.inbound import OutputDrivingStatePort
from dilemma_zone.application.ports.output.dto import OutputRequest
from dilemma_zone.application.ports.output.port import OutputPort
from dilemma_zone.application.state_store import DrivingStateStore, record_evidence


class OutputDrivingStateService(OutputDrivingStatePort):
    """관측·판정 버전을 포함한 주행상태 스냅샷을 출력한다.

    Attributes:

        [데이터 보관]
        store:       주행상태 및 판정결과 저장소

        [데이터 조회]
        clock:       앱의 현재 시각

        [상태 출력]
        output_port: 주행상태 및 현재 유효한 판정 출력기

        [처리 기록]
        evidence:    결과 및 실패 로그 기록기
    """

    def __init__(
        self,
        *,
        store: DrivingStateStore,
        clock: ClockPort,
        output: OutputPort,
        evidence: EvidencePort,
    ) -> None:
        self.store = store
        self.clock = clock
        self.output_port = output
        self.evidence = evidence

    def output(self) -> DeliveryReceipt:
        with self.store.output_lock:
            state = self.store.snapshot()
            now = self.clock.now()
            request = OutputRequest(
                requested_at=now,
                snapshot=state,
                current_decision=state.current_decision(now),
            )
            failure: tuple[Issue, ...] = ()
            try:
                self.output_port.output(request)
            except Exception as exc:
                failure = (
                    Issue(code="output_failed", detail=str(exc) or type(exc).__name__),
                )
            receipt = DeliveryReceipt(
                delivery_key=uuid4().hex,
                semantic_key=str(state.version),
                state_version=state.version,
                decision_version=state.decision_version,
                processed_at=self.clock.now(),
                success=not failure,
                issues=failure,
            )
            self.store.record_delivery(receipt, notification=False)
            record_evidence(
                self.store,
                self.evidence,
                EvidenceRecord(
                    operation="output",
                    recorded_at=receipt.processed_at,
                    snapshot=self.store.snapshot(),
                    issues=failure,
                ),
            )
            return receipt
