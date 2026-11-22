"""선택한 실행 환경에서 알림을 소비하는 어댑터."""

from dilemma_zone.adapter_plugins import AdapterContext
from dilemma_zone.application.ports.notification.dto import NotificationRequest


class DiscardNotifications:
    """외부 출력 장치를 사용하지 않는 실행에서 알림을 버린다."""

    def notify(self, request: NotificationRequest) -> None:
        pass


def build(context: AdapterContext) -> DiscardNotifications:
    return DiscardNotifications()
