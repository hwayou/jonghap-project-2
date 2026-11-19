from .values import Judgement, NotificationIntent


class NotificationPolicy:
    """딜레마존 판정에 따라 경고·해제·판단불가 중 어떤 알림을 보낼지 정한다."""

    def decide(self, judgement: Judgement) -> NotificationIntent:
        return {
            Judgement.STOP_ONLY: NotificationIntent.WARNING,
            Judgement.PASS_ONLY: NotificationIntent.CLEAR,
            Judgement.BOTH: NotificationIntent.CLEAR,
            Judgement.NEITHER: NotificationIntent.WARNING,
            Judgement.UNDETERMINED: NotificationIntent.UNDETERMINED,
            Judgement.OUT_OF_SCOPE: NotificationIntent.CLEAR,
        }[judgement]
