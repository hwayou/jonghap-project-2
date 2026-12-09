from enum import StrEnum


class Judgement(StrEnum):
    STOP = "stop"
    GO = "go"
    NEITHER = "neither"
    UNDETERMINED = "undetermined"
    OUT_OF_SCOPE = "out_of_scope"


class NotificationIntent(StrEnum):
    WARNING = "warning"
    CLEAR = "clear"
    UNDETERMINED = "undetermined"


def classify_conditions(can_stop: bool | None, can_pass: bool | None) -> Judgement:
    """정지·통과 가능 여부를 판정으로 변환한다.

    통과가 가능하면 GO, 정지만 가능하면 STOP, 둘 다 불가능하면 NEITHER다.
    두 값이 모두 None이면 UNDETERMINED다.
    """
    if can_stop is None and can_pass is None:
        return Judgement.UNDETERMINED
    if type(can_stop) is not bool or type(can_pass) is not bool:
        raise ValueError("stop/pass conditions must be two booleans or both unknown")
    if can_pass:
        return Judgement.GO
    return Judgement.STOP if can_stop else Judgement.NEITHER
