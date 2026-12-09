"""딜레마존의 정지·통과 조건 계산 포트."""

from typing import Protocol

from dilemma_zone.application.ports.dilemma_zone_conditions.dto import (
    DilemmaZoneInput,
    DilemmaZoneResult,
)


class CalculateDilemmaZoneConditionsPort(Protocol):
    """검증된 입력으로 정지 가능 여부와 통과 가능 여부를 계산한다.

    결과에는 요청과 같은 세션, 관측 버전, 주행 맥락, 황색 신호 사건,
    설정 버전, 감속도 정책 버전을 담는다. 판단할 수 있으면 두 조건을 각각
    bool로 반환하고, 판단할 수 없으면 둘 다 None으로 두고 사유를 남긴다.

    실행에 실패하면 예외를 일으킨다. 판정 서비스가 실패 사유를 기록하고
    도메인 정책에 따라 알림 상태를 정한다.
    """

    def calculate(self, request: DilemmaZoneInput) -> DilemmaZoneResult: ...
