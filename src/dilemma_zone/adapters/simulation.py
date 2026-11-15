"""모든 값과 판정 결과를 명시적으로 주입하는 시험 어댑터. 추정 성능을 나타내지 않는다."""

from collections.abc import Callable
from dataclasses import replace

from dilemma_zone.application.contracts import (
    DilemmaZoneInput,
    DilemmaZoneResult,
    DrivingContext,
    DrivingObservations,
    EvidenceRecord,
    Issue,
    MotionObservations,
    Movement,
    NotificationRequest,
    Observation,
    ObservationMeta,
    OutputRequest,
    SignalColor,
    SignalState,
    SignalTiming,
    TimePoint,
)


class ManualClock:
    def __init__(self, at: TimePoint) -> None:
        self.at = at

    def now(self) -> TimePoint:
        return self.at

    def advance(self, ns: int) -> None:
        if type(ns) is not int or ns < 0:
            raise ValueError("advance requires nonnegative integer nanoseconds")
        self.at = replace(self.at, ns=self.at.ns + ns)


class ReplayObservations:
    def __init__(self, observations: DrivingObservations) -> None:
        self.current = observations
        self.selected_contexts: list[DrivingContext | None] = []

    def read_direction(self) -> Observation[DrivingContext] | None:
        return self.current.direction

    def read_speed(self) -> Observation[float] | None:
        return self.current.speed

    def read_signal(
        self, context: DrivingContext | None
    ) -> Observation[SignalState] | None:
        self.selected_contexts.append(context)
        return self.current.signal

    def read_timing(
        self, context: DrivingContext | None
    ) -> Observation[SignalTiming] | None:
        return self.current.timing

    def read_motion(self, context: DrivingContext | None) -> MotionObservations:
        return self.current.motion


class InjectedDecisionAlgorithm:
    """네 조건 조합의 흐름을 시험한다. 정지·통과 수식은 구현하지 않는다."""

    def __init__(self, can_stop: bool | None, can_pass: bool | None) -> None:
        self.can_stop = can_stop
        self.can_pass = can_pass
        self.calls: list[DilemmaZoneInput] = []
        self.on_evaluate: Callable[[DilemmaZoneInput], None] | None = None

    def evaluate(self, request: DilemmaZoneInput) -> DilemmaZoneResult:
        self.calls.append(request)
        if self.on_evaluate is not None:
            self.on_evaluate(request)
        return DilemmaZoneResult(
            session_id=request.session_id,
            observation_version=request.observation_version,
            context=request.context,
            yellow_event_id=request.yellow_event_id,
            can_stop=self.can_stop,
            can_pass=self.can_pass,
            algorithm_version="injected-test-v1",
            configuration_version=request.parameters.version,
            issues=(
                Issue(code="injected_unknown", detail="test result is undetermined"),
            )
            if self.can_stop is None and self.can_pass is None
            else (),
        )


class MemoryEvidence:
    def __init__(self) -> None:
        self.records: list[EvidenceRecord] = []
        self.fail = False

    def record(self, record: EvidenceRecord) -> None:
        if self.fail:
            raise OSError("simulated evidence failure")
        self.records.append(record)


class MemoryNotifications:
    def __init__(self) -> None:
        self.requests: list[NotificationRequest] = []
        self.delivered: dict[str, NotificationRequest] = {}
        self.failures_remaining = 0

    def notify(self, request: NotificationRequest) -> None:
        self.requests.append(request)
        if self.failures_remaining:
            self.failures_remaining -= 1
            raise OSError("simulated notification failure")
        self.delivered.setdefault(request.delivery_key, request)


class MemoryOutput:
    def __init__(self) -> None:
        self.requests: list[OutputRequest] = []
        self.fail = False

    def output(self, request: OutputRequest) -> None:
        self.requests.append(request)
        if self.fail:
            raise OSError("simulated output failure")


def synthetic_observations(at: TimePoint) -> DrivingObservations:
    """실제 측정값이 아닌 고정 시험 입력. 모든 수치는 테스트·데모에서만 사용한다."""
    context = DrivingContext(
        approach_id="test-approach",
        movement=Movement.STRAIGHT,
        signal_id="test-signal",
        stop_line_id="test-line",
    )

    def sample[T](value: T, name: str, target_id: str | None = None) -> Observation[T]:
        return Observation(
            value=value,
            meta=ObservationMeta(
                session_id="test-session",
                record_id=f"test-{name}-{at.ns}",
                provider_id="synthetic-replay",
                source_at=at,
                received_at=at,
                aligned_at=at,
                origin="synthetic",
                target_id=target_id,
            ),
        )

    return DrivingObservations(
        direction=sample(context, "direction"),
        speed=sample(10.0, "speed"),
        signal=sample(
            SignalState(
                approach_id="test-approach",
                signal_id="test-signal",
                movement=Movement.STRAIGHT,
                color=SignalColor.YELLOW,
                yellow_event_id="test-yellow-event",
                yellow_started_at=TimePoint(
                    clock_id=at.clock_id, ns=at.ns - 1_000_000_000
                ),
            ),
            "signal",
            "test-signal",
        ),
        timing=sample(
            SignalTiming(
                signal_id="test-signal",
                movement=Movement.STRAIGHT,
                yellow_duration_s=10.0,
            ),
            "timing",
            "test-signal",
        ),
        motion=MotionObservations(
            distance=sample(30.0, "distance", "test-line"),
            arrival_time=sample(2.0, "arrival", "test-line"),
            acceleration=sample(0.0, "acceleration", "test-line"),
        ),
    )
