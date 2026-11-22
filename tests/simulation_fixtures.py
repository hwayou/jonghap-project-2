"""미리 정한 센서 관측과 계산 결과를 제공하는 테스트 도구."""

from collections.abc import Callable
from dataclasses import replace

from dilemma_zone.adapter_plugins import AdapterContext
from dilemma_zone.application.ports.camera.dto import CameraFrame, DepthImage, RgbImage
from dilemma_zone.application.ports.clock.port import ClockPort
from dilemma_zone.application.ports.common.dto import (
    DrivingContext,
    DrivingObservations,
    Issue,
    MotionObservations,
    Movement,
    Observation,
    ObservationMeta,
    SignalColor,
    SignalState,
    SignalTiming,
    TimePoint,
)
from dilemma_zone.application.ports.dilemma_zone_conditions.dto import (
    DilemmaZoneInput,
    DilemmaZoneResult,
)
from dilemma_zone.application.ports.evidence.dto import EvidenceRecord
from dilemma_zone.application.ports.imu.dto import ImuSample, Vector3
from dilemma_zone.application.ports.model_inference.dto import (
    ModelInput,
    ModelResult,
    PerceptionObservations,
)
from dilemma_zone.application.ports.notification.dto import NotificationRequest
from dilemma_zone.application.ports.output.dto import OutputRequest


class ManualClock:
    """advance()를 호출할 때만 지정한 나노초만큼 흐르는 시험용 시계."""

    def __init__(self, at: TimePoint) -> None:
        self.at = at

    def now(self) -> TimePoint:
        return self.at

    def advance(self, ns: int) -> None:
        if type(ns) is not int or ns < 0:
            raise ValueError("advance requires nonnegative integer nanoseconds")
        self.at = replace(self.at, ns=self.at.ns + ns)


class ReplayObservations:
    """속도 어댑터와 시험용 모델이 함께 읽는 모의 주행 관측을 보관한다."""

    def __init__(self, observations: DrivingObservations) -> None:
        self.current = observations

    def read_speed(self) -> Observation[float] | None:
        return self.current.speed


class _SyntheticSensor:
    def __init__(self, clock: ClockPort, session_id: str) -> None:
        self.clock = clock
        self.session_id = session_id
        self.sequence = 0
        self.captured_at: Callable[[], TimePoint] | None = None

    def _next_meta(self, name: str) -> ObservationMeta:
        self.sequence += 1
        received = self.clock.now()
        at = self.captured_at() if self.captured_at is not None else received
        return ObservationMeta(
            session_id=self.session_id,
            record_id=f"{name}-{self.sequence}",
            provider_id=f"synthetic-{name}",
            source_at=at,
            received_at=received,
            aligned_at=at,
            origin="synthetic",
        )


class SyntheticCamera(_SyntheticSensor):
    def read_frames(self) -> tuple[CameraFrame, ...]:
        return (
            CameraFrame(
                meta=replace(
                    self._next_meta("frame"), calibration_id="synthetic-camera-v1"
                ),
                rgb=RgbImage(
                    data=b"\xff\x00\x00\x00\xff\x00\x00\x00\xff"
                    + bytes((self.sequence % 256, 0, 0)),
                    encoding="rgb8",
                    width=2,
                    height=2,
                ),
                depth=DepthImage(
                    data=b"\xe8\x03" * 4,
                    width=2,
                    height=2,
                    scale_m=0.001,
                ),
            ),
        )


class SyntheticImu(_SyntheticSensor):
    def read_samples(self) -> tuple[ImuSample, ...]:
        return (
            ImuSample(
                meta=self._next_meta("imu"),
                acceleration_mps2=Vector3(x=0.0, y=0.0, z=0.0),
                angular_velocity_rad_s=Vector3(x=0.0, y=0.0, z=0.0),
            ),
        )


class InjectedModel:
    """미리 지정한 관측값을 입력 프레임에 대한 모델 결과로 반환한다."""

    def __init__(
        self,
        model_id: str,
        observations: Callable[[], PerceptionObservations],
        *,
        record_calls: bool = True,
    ) -> None:
        self.model_id = model_id
        self.observations = observations
        self.record_calls = record_calls
        self.calls: list[ModelInput] = []
        self.on_infer: Callable[[ModelInput], None] | None = None

    def infer(self, model_input: ModelInput) -> ModelResult:
        if self.record_calls:
            self.calls.append(model_input)
        if self.on_infer is not None:
            self.on_infer(model_input)
        return ModelResult(
            model_id=self.model_id,
            model_version="injected-model-v1",
            input_sequence=model_input.sequence,
            frame_id=model_input.frame.meta.record_id,
            input_at=(
                model_input.frame.meta.aligned_at or model_input.frame.meta.source_at
            ),
            observations=self.observations(),
        )


def injected_models(
    source: ReplayObservations,
    *,
    model_ids: tuple[str, str] = ("model-1", "model-2"),
    record_calls: bool = True,
) -> dict[str, InjectedModel]:
    # 시험에서는 두 모델이 각각 신호와 차량 움직임을 맡는다.
    def first() -> PerceptionObservations:
        o = source.current
        return PerceptionObservations(
            direction=o.direction, signal=o.signal, timing=o.timing
        )

    def second() -> PerceptionObservations:
        return PerceptionObservations(motion=source.current.motion)

    return {
        model_id: InjectedModel(model_id, observations, record_calls=record_calls)
        for model_id, observations in zip(model_ids, (first, second), strict=True)
    }


class InjectedConditionCalculator:
    """미리 지정한 정지·통과 가능 여부를 반환해 각 조합의 판정 흐름을 시험한다."""

    def __init__(
        self,
        can_stop: bool | None,
        can_pass: bool | None,
        *,
        record_calls: bool = True,
    ) -> None:
        self.can_stop = can_stop
        self.can_pass = can_pass
        self.record_calls = record_calls
        self.calls: list[DilemmaZoneInput] = []
        self.on_calculate: Callable[[DilemmaZoneInput], None] | None = None

    def calculate(self, request: DilemmaZoneInput) -> DilemmaZoneResult:
        if self.record_calls:
            self.calls.append(request)
        if self.on_calculate is not None:
            self.on_calculate(request)
        return DilemmaZoneResult(
            session_id=request.session_id,
            observation_version=request.observation_version,
            context=request.context,
            yellow_event_id=request.yellow_event_id,
            can_stop=self.can_stop,
            can_pass=self.can_pass,
            algorithm_version="injected-test-v1",
            configuration_version=request.parameters.version,
            deceleration_policy_version=request.deceleration_policy.version,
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


def synthetic_observations(
    at: TimePoint, *, session_id: str = "test-session"
) -> DrivingObservations:
    """지정한 세션과 시각을 기준으로 테스트와 데모에 쓸 모의 관측을 만든다."""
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
                session_id=session_id,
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
                )
                if at.ns >= 1_000_000_000
                else None,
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


def build_clock(context: AdapterContext) -> ManualClock:
    return ManualClock(context.clock.now())


def build_camera(context: AdapterContext) -> SyntheticCamera:
    return SyntheticCamera(context.clock, context.session_id)


def build_imu(context: AdapterContext) -> SyntheticImu:
    return SyntheticImu(context.clock, context.session_id)


def build_speed(context: AdapterContext) -> ReplayObservations:
    return ReplayObservations(
        synthetic_observations(context.clock.now(), session_id=context.session_id)
    )


def build_model(context: AdapterContext) -> InjectedModel:
    assert context.model_id is not None
    return injected_models(build_speed(context), model_ids=("traffic", "stopline"))[
        context.model_id
    ]


def build_algorithm(context: AdapterContext) -> InjectedConditionCalculator:
    return InjectedConditionCalculator(True, False)


def build_notifications(context: AdapterContext) -> MemoryNotifications:
    return MemoryNotifications()


def build_evidence(context: AdapterContext) -> MemoryEvidence:
    return MemoryEvidence()


def build_output(context: AdapterContext) -> MemoryOutput:
    return MemoryOutput()
