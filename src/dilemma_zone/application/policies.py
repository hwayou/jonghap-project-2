"""판정 계산·관측 검증·알림 반복에 주입하는 정책 설정."""

from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True, slots=True)
class SkewCheck:
    """관측 시각 차이와 그 비교에 실제 적용한 허용치."""

    ns: int
    limit_ns: int

    @property
    def exceeded(self) -> bool:
        return self.ns > self.limit_ns


@dataclass(frozen=True, slots=True, kw_only=True)
class DilemmaParameters:
    version: str
    source: str
    reaction_time_s: float
    time_margin_s: float
    distance_margin_m: float

    def __post_init__(self) -> None:
        if not self.version.strip() or not self.source.strip():
            raise ValueError("parameters require version and source")
        values = (
            self.reaction_time_s,
            self.time_margin_s,
            self.distance_margin_m,
        )
        if any(not isfinite(v) or v < 0 for v in values):
            raise ValueError("parameters must be finite and nonnegative")


@dataclass(frozen=True, slots=True, kw_only=True)
class ValidationPolicy:
    """관측의 유효기간, 관측 시각 간 최대 차이, 판단불가 후 복구 기한을 나노초로 지정한다."""

    max_age_ns: int
    max_skew_ns: int
    recovery_window_ns: int
    require_arrival_time: bool
    require_acceleration: bool
    max_speed_skew_ns: int | None = None

    def __post_init__(self) -> None:
        intervals: tuple[int, ...] = (self.max_age_ns, self.max_skew_ns, self.recovery_window_ns)
        if self.max_speed_skew_ns is not None:
            intervals += (self.max_speed_skew_ns,)
        if any(type(v) is not int or v < 0 for v in intervals):
            raise ValueError("validation intervals must be nonnegative integer ns")


@dataclass(frozen=True, slots=True, kw_only=True)
class DeliveryPolicy:
    """같은 알림을 성공적으로 전달한 뒤 다시 보내기까지의 최소 간격을 정한다.

    repeat_interval_ns가 None이면 직전에 성공한 알림과 내용이 같을 때 전달을 건너뛴다.
    """

    repeat_interval_ns: int | None

    def __post_init__(self) -> None:
        v = self.repeat_interval_ns
        if v is not None and (type(v) is not int or v <= 0):
            raise ValueError("repeat interval must be positive integer ns or None")
