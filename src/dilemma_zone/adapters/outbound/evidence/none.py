"""기록을 생략하는 근거 저장 어댑터."""

from dilemma_zone.adapter_plugins import AdapterContext
from dilemma_zone.application.ports.evidence.dto import EvidenceRecord


class DiscardEvidence:
    def record(self, record: EvidenceRecord) -> None:
        pass


def build(context: AdapterContext) -> DiscardEvidence:
    return DiscardEvidence()
