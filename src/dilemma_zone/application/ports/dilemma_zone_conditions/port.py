"""딜레마존의 정지·통과 조건 계산 포트."""

from typing import Protocol

from dilemma_zone.application.ports.dilemma_zone_conditions.dto import (
    DilemmaZoneInput,
    DilemmaZoneResult,
)


class CalculateDilemmaZoneConditionsPort(Protocol):
    """정지·통과 조건의 계산을 교체 가능한 외부 알고리즘에 맡긴다.

    UC-02가 검증한 관측·판정 시각·설정을 DilemmaZoneInput으로 전달하고,
    판정 어댑터가 알고리즘을 실행해 DilemmaZoneResult를 반환한다.
    결과의 세션·관측 버전·대상·황색 사건·설정 및 감속도 정책 버전은 요청과 대응해야 한다.
    두 조건은 bool 두 개로, 판단불가는 둘 다 None과 사유로 표현한다.

    경고 여부는 UC-02가 별도의 내부 도메인 알림 정책으로 결정한다.
    실행 실패는 예외로 알리며, UC-02가 이를 판단불가 사유로 기록한다.
    """

    def calculate(self, request: DilemmaZoneInput) -> DilemmaZoneResult: ...
