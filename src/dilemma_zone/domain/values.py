from enum import StrEnum


class Judgement(StrEnum):
    STOP_ONLY = "stop_only"
    PASS_ONLY = "pass_only"
    BOTH = "both"
    NEITHER = "neither"
    UNDETERMINED = "undetermined"
    OUT_OF_SCOPE = "out_of_scope"


class NotificationIntent(StrEnum):
    WARNING = "warning"
    CLEAR = "clear"
    UNDETERMINED = "undetermined"


def classify_conditions(can_stop: bool | None, can_pass: bool | None) -> Judgement:
    """정지·통과 가능 여부를 판정으로 변환한다.

    두 값이 모두 None이면 판단불가다. 그 밖에는 두 값이 모두 bool이어야 한다.
    """
    if can_stop is None and can_pass is None:
        return Judgement.UNDETERMINED
    if type(can_stop) is not bool or type(can_pass) is not bool:
        raise ValueError("stop/pass conditions must be two booleans or both unknown")
    return {
        (True, False): Judgement.STOP_ONLY,
        (False, True): Judgement.PASS_ONLY,
        (True, True): Judgement.BOTH,
        (False, False): Judgement.NEITHER,
    }[can_stop, can_pass]
