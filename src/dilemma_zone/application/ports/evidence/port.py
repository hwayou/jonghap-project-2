"""처리 결과와 판정 근거 기록 포트."""

from typing import Protocol

from dilemma_zone.application.ports.evidence.dto import EvidenceRecord


class EvidencePort(Protocol):
    """작업 종류와 시각, 당시 주행상태와 실패 사유를 기록한다.

    판정 작업은 상태에 반영되지 않은 판정도 추적할 수 있도록 요청에 담긴
    decision을 함께 보존한다. 기록에 실패하면 예외를 일으킨다.
    """

    def record(self, record: EvidenceRecord) -> None: ...
