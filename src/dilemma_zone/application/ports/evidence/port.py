"""처리 결과와 판정 근거 기록 포트."""

from typing import Protocol

from dilemma_zone.application.ports.evidence.dto import EvidenceRecord


class EvidencePort(Protocol):
    """수집·판정·알림·출력의 근거를 외부 기록 수단에 남긴다.

    UC-01~04가 호출하고 파일·DB·시험용 메모리 기록 어댑터가 구현한다.
    record의 작업 종류·시각·스냅샷·실패 사유를 함께 기록한다. 판정 작업에서는
    별도의 decision도 보존해, 새 관측 때문에 폐기된 결과를 추적할 수 있다.
    기록 예외는 앱이 recording_issue에 남기며 판정·전달 결과와 구분한다.
    """

    def record(self, record: EvidenceRecord) -> None: ...
