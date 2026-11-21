"""근거를 저장하지 않는 실행에 사용하는 기록 어댑터."""

from dilemma_zone.application.ports.evidence.dto import EvidenceRecord


class DiscardEvidence:
    def record(self, record: EvidenceRecord) -> None:
        pass
