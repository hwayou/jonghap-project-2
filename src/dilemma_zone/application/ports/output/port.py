"""주행상태 출력 포트."""

from typing import Protocol

from dilemma_zone.application.ports.output.dto import OutputRequest


class OutputPort(Protocol):
    """공통 주행상태의 한 스냅샷을 화면 등의 출력 수단으로 전달한다.

    UC-04가 호출하고 화면·모니터링 어댑터가 구현한다. request.snapshot에서
    관측·처리 상태를 읽고, 현재 유효한 판정은 current_decision로 확인한다.
    current_decision가 None이면 대기·만료 상태를 구분해 표시한다.
    표시 형식은 어댑터에서 정하며, 출력 실패는 예외로 알린다.
    """

    def output(self, request: OutputRequest) -> None: ...
