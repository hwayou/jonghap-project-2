"""시작 설정에 따라 각 포트의 어댑터를 선택한다."""

from collections.abc import Callable, Mapping
from contextlib import ExitStack
from dataclasses import dataclass
from typing import cast

from dilemma_zone.application.ports.camera.port import ReadCameraFramesPort
from dilemma_zone.application.ports.clock.port import ClockPort
from dilemma_zone.application.ports.common.dto import TimePoint
from dilemma_zone.application.ports.deceleration.port import (
    ReadDecelerationValuePort,
)
from dilemma_zone.application.ports.dilemma_zone_conditions.port import (
    CalculateDilemmaZoneConditionsPort,
)
from dilemma_zone.application.ports.evidence.port import EvidencePort
from dilemma_zone.application.ports.imu.port import ReadImuSamplesPort
from dilemma_zone.application.ports.model_inference.port import ModelInferencePort
from dilemma_zone.application.ports.notification.port import NotificationPort
from dilemma_zone.application.ports.output.port import OutputPort
from dilemma_zone.application.ports.speed.port import (
    EstimateSpeedPort,
    ReadSpeedObservationPort,
)

from .adapter_plugins import AdapterContext, load_adapter_factory
from .adapters.outbound.console import ConsoleOutput
from .adapters.outbound.deceleration import FixedDecelerationAdapter
from .adapters.outbound.evidence import DiscardEvidence
from .adapters.outbound.kinematic import KinematicConditions
from .adapters.outbound.monotonic_clock import MonotonicClock
from .adapters.outbound.notification import DiscardNotifications
from .adapters.outbound.video_file import ReplayFrameClock, VideoFileCamera, is_video_path
from .settings import MODEL_ROLES, Settings

PORT_METHODS = {
    "clock": "now",
    "camera": "read_frames",
    "imu": "read_samples",
    "speed": "read_speed",
    "traffic": "infer",
    "stopline": "infer",
    "algorithm": "calculate",
    "deceleration": "read_deceleration_value",
    "notification": "notify",
    "output": "output",
    "evidence": "record",
}


@dataclass(frozen=True, slots=True, kw_only=True)
class AdapterBindings:
    """한 세션의 유스케이스가 사용할 어댑터를 역할별로 묶는다.

    models의 키는 버퍼에 등록하고 추론 결과에서 확인할 모델 ID다.
    """

    clock: ClockPort
    camera: ReadCameraFramesPort
    imu: ReadImuSamplesPort | None
    speed: ReadSpeedObservationPort | EstimateSpeedPort
    models: Mapping[str, ModelInferencePort]
    algorithm: CalculateDilemmaZoneConditionsPort
    deceleration: ReadDecelerationValuePort
    notification: NotificationPort
    output: OutputPort
    evidence: EvidencePort


def _builtin[T](
    implementation: type[T], build: Callable[[], T], *legacy_names: str
) -> dict[str, Callable[[], T]]:
    path = f"{implementation.__module__}:{implementation.__name__}"
    return dict.fromkeys((path, *legacy_names), build)


@dataclass(frozen=True, slots=True)
class _ConfiguredStartClock:
    initial_time: TimePoint

    def now(self) -> TimePoint:
        return self.initial_time


def build_adapters(
    settings: Settings,
    *,
    resources: ExitStack | None = None,
    sync: bool = False,
) -> AdapterBindings:
    """설정에서 지정한 어댑터를 생성한다. 지원하지 않는 이름이면 ValueError를 일으킨다."""
    selected = settings.adapters
    clock: ClockPort = _ConfiguredStartClock(settings.clock)

    def external(role: str, adapter_id: str) -> object:
        factory = load_adapter_factory(role, adapter_id)
        if resources is None:
            raise ValueError(
                f"external {role} adapter requires a session resource stack"
            )
        options = dict(settings.adapter_options.get(role, {}))
        model_path = settings.model_paths.get(role)
        video_speed = role == "speed" and model_path is not None
        if model_path is not None:
            options["model_path"] = str(settings.config_dir / model_path)
        elif role == "speed":
            options.pop("model_path", None)
        adapter = factory(
            AdapterContext(
                session_id=settings.session_id,
                clock=clock,
                config_dir=settings.config_dir,
                options=options,
                resources=resources,
                model_id=role if role in MODEL_ROLES or video_speed else None,
            ),
        )
        method = "estimate_speed" if video_speed else PORT_METHODS[role]
        if not callable(getattr(adapter, method, None)):
            raise TypeError(f"adapter {role}.{adapter_id} must implement {method}()")
        return adapter

    def select[T](role: str, builtins: Mapping[str, Callable[[], T]]) -> T:
        name = getattr(selected, role)
        build = builtins.get(name)
        return build() if build is not None else cast(T, external(role, name))

    if sync and is_video_path(selected.camera):
        clock = ReplayFrameClock(settings.session_id)
    else:
        clock = select(
            "clock",
            _builtin(
                MonotonicClock, lambda: MonotonicClock(settings.clock.clock_id), "monotonic"
            ),
        )

    camera: ReadCameraFramesPort
    if is_video_path(selected.camera):
        if resources is None:
            raise ValueError("video file camera requires a session resource stack")
        file_camera = VideoFileCamera(
            selected.camera,
            clock,
            config_dir=settings.config_dir,
            session_id=settings.session_id,
        )
        resources.callback(file_camera.close)
        camera = file_camera
    else:
        camera = cast(ReadCameraFramesPort, external("camera", selected.camera))

    imu = None
    if settings.imu_enabled:
        if selected.imu is None:
            raise ValueError("IMU is enabled but no IMU adapter was selected")
        imu = cast(ReadImuSamplesPort, external("imu", selected.imu))

    speed_factory = selected.speed
    # 구 설정의 기본 구현 경로도 [models].speed 하나로 전환할 수 있다.
    if speed_factory in (
        "dilemma_zone.adapters.outbound.speed:UnavailableSpeed",
        "dilemma_zone.adapters.outbound.flexinet_speed:FlexiNetSpeed",
    ):
        speed_factory = "dilemma_zone.adapters.outbound.speed:build_speed"
    return AdapterBindings(
        clock=clock,
        camera=camera,
        imu=imu,
        speed=cast(
            ReadSpeedObservationPort | EstimateSpeedPort,
            external("speed", speed_factory),
        ),
        models={
            role: cast(ModelInferencePort, external(role, getattr(selected, role)))
            for role in MODEL_ROLES
        },
        algorithm=select(
            "algorithm", _builtin(KinematicConditions, KinematicConditions)
        ),
        deceleration=select(
            "deceleration",
            _builtin(FixedDecelerationAdapter, FixedDecelerationAdapter, "fixed"),
        ),
        notification=select(
            "notification",
            _builtin(DiscardNotifications, DiscardNotifications),
        ),
        output=select(
            "output",
            _builtin(ConsoleOutput, ConsoleOutput, "console"),
        ),
        evidence=select(
            "evidence",
            _builtin(DiscardEvidence, DiscardEvidence, "none"),
        ),
    )
