from typing import Protocol

from .models import (
    DeliveryReceipt,
    DilemmaZoneInput,
    DilemmaZoneResult,
    DrivingContext,
    DrivingStateViewModel,
    EvidenceRecord,
    MotionObservations,
    NotificationRequest,
    Observation,
    OutputRequest,
    SignalState,
    SignalTiming,
    TimePoint,
)


class ClockPort(Protocol):
    def now(self) -> TimePoint: ...


class ReadSpeedObservationPort(Protocol):
    def read_speed(self) -> Observation[float] | None: ...


class ReadDirectionPort(Protocol):
    def read_direction(self) -> Observation[DrivingContext] | None: ...


class ReadSignalPort(Protocol):
    def read_signal(
        self, context: DrivingContext | None
    ) -> Observation[SignalState] | None: ...


class ReadMotionPort(Protocol):
    def read_motion(self, context: DrivingContext | None) -> MotionObservations: ...


class ReadSignalTimingPort(Protocol):
    def read_timing(
        self, context: DrivingContext | None
    ) -> Observation[SignalTiming] | None: ...


class EvaluateDilemmaZonePort(Protocol):
    def evaluate(self, request: DilemmaZoneInput) -> DilemmaZoneResult: ...


class NotificationPort(Protocol):
    """재시도는 같은 delivery_key를 사용한다. 어댑터는 이를 중복 제거에 사용한다."""

    def notify(self, request: NotificationRequest) -> None: ...


class OutputPort(Protocol):
    def output(self, request: OutputRequest) -> None: ...


class EvidencePort(Protocol):
    def record(self, record: EvidenceRecord) -> None: ...


class CollectDrivingStatePort(Protocol):
    def collect(self) -> DrivingStateViewModel: ...


class EvaluateDrivingStatePort(Protocol):
    def evaluate(self) -> DrivingStateViewModel: ...


class DeliverNotificationPort(Protocol):
    def deliver(self) -> DeliveryReceipt | None: ...


class OutputDrivingStatePort(Protocol):
    def output(self) -> DeliveryReceipt: ...
