"""경고·해제·판단불가 알림 전달 포트."""

from typing import Protocol

from dilemma_zone.application.ports.notification.dto import NotificationRequest


class NotificationPort(Protocol):
    """요청에 담긴 경고·해제·판단불가 상태를 운전자에게 알린다.

    같은 전달을 재시도할 때는 delivery_key가 같다. 어댑터는 이 키로 중복
    알림을 막고, 전달에 실패하면 예외를 일으킨다. 성공한 알림을 다시 보낼
    시점은 알림 서비스가 정한다.
    """

    def notify(self, request: NotificationRequest) -> None: ...
