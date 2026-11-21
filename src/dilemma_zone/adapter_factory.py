"""시작 설정에 따라 각 포트의 어댑터를 선택한다."""

from collections.abc import Callable, Mapping
from contextlib import ExitStack
from dataclasses import dataclass
from functools import cache
from typing import cast

from dilemma_zone.application.ports.camera.port import ReadCameraFramesPort
from dilemma_zone.application.ports.clock.port import ClockPort
from dilemma_zone.application.ports.deceleration_policy.port import (
    ReadDecelerationPolicyPort,
)
from dilemma_zone.application.ports.dilemma_zone_conditions.port import (
    CalculateDilemmaZoneConditionsPort,
)
from dilemma_zone.application.ports.evidence.port import EvidencePort
from dilemma_zone.application.ports.imu.port import ReadImuSamplesPort
from dilemma_zone.application.ports.model_inference.port import ModelInferencePort
from dilemma_zone.application.ports.notification.port import NotificationPort
from dilemma_zone.application.ports.output.port import OutputPort
from dilemma_zone.application.ports.speed.port import ReadSpeedObservationPort

from .adapter_plugins import AdapterContext, load_adapter_factory
from .adapters.outbound.console import ConsoleOutput
from .adapters.outbound.deceleration import FixedDecelerationPolicyAdapter
from .adapters.outbound.monotonic_clock import MonotonicClock
from .adapters.outbound.video_file import VideoFileCamera, is_video_path
from .adapters.simulation import (
    DiscardEvidence,
    InjectedConditionCalculator,
    InjectedModel,
    ManualClock,
    MemoryEvidence,
    MemoryNotifications,
    MemoryOutput,
    ReplayObservations,
    SyntheticCamera,
    SyntheticImu,
    injected_models,
    synthetic_observations,
)
from .settings import Settings


@dataclass(frozen=True, slots=True, kw_only=True)
class AdapterBindings:
    """한 세션의 유스케이스가 사용할 어댑터를 역할별로 묶는다.

    models의 키는 버퍼에 등록하고 추론 결과에서 확인할 모델 ID다.
    """

    clock: ClockPort
    camera: ReadCameraFramesPort
    imu: ReadImuSamplesPort | None
    speed: ReadSpeedObservationPort
    models: Mapping[str, ModelInferencePort]
    algorithm: CalculateDilemmaZoneConditionsPort
    deceleration_policy: ReadDecelerationPolicyPort
    notification: NotificationPort
    output: OutputPort
    evidence: EvidencePort


def _select[T](role: str, name: str, factories: Mapping[str, Callable[[], T]]) -> T:
    if name not in factories:
        raise ValueError(
            f"unsupported {role} adapter {name!r}; choose from: {', '.join(factories)}"
        )
    return factories[name]()


def build_adapters(
    settings: Settings,
    *,
    resources: ExitStack | None = None,
    record_simulation_calls: bool = True,
) -> AdapterBindings:
    """설정에서 지정한 어댑터를 생성한다. 지원하지 않는 이름이면 ValueError를 일으킨다."""
    selected = settings.adapters
    clock: ClockPort = _select(
        "clock",
        selected.clock,
        {
            "manual": lambda: ManualClock(settings.clock),
            "monotonic": lambda: MonotonicClock(settings.clock.clock_id),
        },
    )

    def external(role: str, adapter_id: str, model_id: str | None = None) -> object:
        factory = load_adapter_factory(role, adapter_id)
        if resources is None:
            raise ValueError(f"external {role} adapter requires a session resource stack")
        options = dict(settings.adapter_options.get(role, {}))
        model_name = {
            "model_1": "traffic",
            "model_2": "stopline",
            "speed": "speed",
        }.get(role)
        model_path = (
            settings.model_paths.get(model_name) if model_name is not None else None
        )
        if model_path is not None:
            options["model_path"] = str(settings.config_dir / model_path)
        adapter = factory(
            AdapterContext(
                session_id=settings.session_id,
                clock=clock,
                config_dir=settings.config_dir,
                options=options,
                resources=resources,
                model_id=model_id,
            ),
        )
        method = {
            "camera": "read_frames",
            "speed": "read_speed",
            "model_1": "infer",
            "model_2": "infer",
        }[role]
        if not callable(getattr(adapter, method, None)):
            raise TypeError(f"adapter {role}.{adapter_id} must implement {method}()")
        return adapter

    # 속도 어댑터와 두 시험용 모델이 같은 주행 상황을 읽도록 한다.
    @cache
    def source() -> ReplayObservations:
        return ReplayObservations(
            synthetic_observations(
                clock.now(),
                session_id=settings.session_id,
            )
        )

    @cache
    def models() -> dict[str, InjectedModel]:
        return injected_models(source(), record_calls=record_simulation_calls)

    output_factories: Mapping[str, Callable[[], OutputPort]] = {
        "memory": MemoryOutput,
        "console": ConsoleOutput,
    }
    camera: ReadCameraFramesPort
    if selected.camera == "synthetic":
        camera = SyntheticCamera(clock, settings.session_id)
    elif is_video_path(selected.camera):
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

    return AdapterBindings(
        clock=clock,
        camera=camera,
        imu=(
            _select(
                "imu",
                selected.imu,
                {"synthetic": lambda: SyntheticImu(clock, settings.session_id)},
            )
            if settings.imu_enabled
            else None
        ),
        speed=(
            source()
            if selected.speed in ("synthetic", "replay")
            else cast(ReadSpeedObservationPort, external("speed", selected.speed))
        ),
        models={
            model_id: (
                models()[model_id]
                if adapter_id == "injected"
                else cast(ModelInferencePort, external(role, adapter_id, model_id))
            )
            for model_id, role, adapter_id in (
                ("model-1", "model_1", selected.model_1),
                ("model-2", "model_2", selected.model_2),
            )
        },
        algorithm=_select(
            "algorithm",
            selected.algorithm,
            {
                "injected": lambda: InjectedConditionCalculator(
                    True, False, record_calls=record_simulation_calls
                ),
            },
        ),
        deceleration_policy=_select(
            "deceleration_policy",
            selected.deceleration_policy,
            {
                "fixed": lambda: FixedDecelerationPolicyAdapter(
                    settings.deceleration_policy
                )
            },
        ),
        notification=_select(
            "notification",
            selected.notification,
            {
                "memory": MemoryNotifications,
            },
        ),
        output=_select("output", selected.output, output_factories),
        evidence=_select(
            "evidence",
            selected.evidence,
            {"memory": MemoryEvidence, "none": DiscardEvidence},
        ),
    )
