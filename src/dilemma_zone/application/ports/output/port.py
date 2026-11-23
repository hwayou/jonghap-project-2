"""주행상태 출력 포트."""

from typing import Protocol

from dilemma_zone.application.ports.output.dto import OutputRequest


class OutputPort(Protocol):
    """주행상태 스냅샷과 출력 요청 시점에 유효한 판정을 표시한다.

    현재 판정은 요청의 current_decision에서 읽는다. 값이 None이면 판정 대기와
    기존 판정의 효력 상실을 스냅샷에서 구분한다. 출력에 실패하면 예외를 일으킨다.
    """

    def output(self, request: OutputRequest) -> None: ...
