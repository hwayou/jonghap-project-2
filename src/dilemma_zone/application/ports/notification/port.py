"""경고·해제·판단불가 알림 전달 포트."""

from typing import Protocol

from dilemma_zone.application.ports.notification.dto import NotificationRequest


class NotificationPort(Protocol):
    """결정된 경고·해제·판단불가 상태를 실제 알림 수단에 전달한다.

    UC-03이 호출하고 소리·음성·LED 등의 어댑터가 구현한다. request에는
    요구 알림 상태와 판정 근거가 들어 있으며, 어댑터는 이를 실제 표현으로
    변환한다. 호출 실패는 예외로 알리고 UC-03이 전달 실패로 기록한다.

    같은 전달의 재시도는 동일한 delivery_key를 사용한다. 어댑터는 이 키로
    중복 실행을 제거해야 하며, 정상 반환 후의 반복 여부는 UC-03이 관리한다.
    """

    def notify(self, request: NotificationRequest) -> None: ...
