from .values import Judgement, NotificationIntent


class NotificationPolicy:
    """설계 문서의 '판정 결과와 알림 원칙' 표. 실제 전달은 수행하지 않는다."""

    def decide(self, judgement: Judgement) -> NotificationIntent:
        return {
            Judgement.STOP_ONLY: NotificationIntent.WARNING,
            Judgement.PASS_ONLY: NotificationIntent.CLEAR,
            Judgement.BOTH: NotificationIntent.CLEAR,
            Judgement.NEITHER: NotificationIntent.WARNING,
            Judgement.UNDETERMINED: NotificationIntent.UNDETERMINED,
            Judgement.OUT_OF_SCOPE: NotificationIntent.CLEAR,
        }[judgement]
