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
from .settings import MODEL_ROLES, Settings

PORT_METHODS = {
    "clock": "now",
    "camera": "read_frames",
    "imu": "read_samples",
    "speed": "read_speed",
    "traffic": "infer",
    "stopline": "infer",
    "algorithm": "calculate",
    "deceleration_policy": "read_policy",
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
    speed: ReadSpeedObservationPort
    models: Mapping[str, ModelInferencePort]
    algorithm: CalculateDilemmaZoneConditionsPort
    deceleration_policy: ReadDecelerationPolicyPort
    notification: NotificationPort
    output: OutputPort
    evidence: EvidencePort


def _builtin[T](
    implementation: type[T], build: Callable[[], T], *legacy_names: str
) -> dict[str, Callable[[], T]]:
    path = f"{implementation.__module__}:{implementation.__name__}"
    return dict.fromkeys((path, *legacy_names), build)


def build_adapters(
    settings: Settings,
    *,
    resources: ExitStack | None = None,
    record_simulation_calls: bool = True,
) -> AdapterBindings:
    """설정에서 지정한 어댑터를 생성한다. 지원하지 않는 이름이면 ValueError를 일으킨다."""
    selected = settings.adapters
    clock: ClockPort = ManualClock(settings.clock)

    def external(role: str, adapter_id: str) -> object:
        factory = load_adapter_factory(role, adapter_id)
        if resources is None:
            raise ValueError(f"external {role} adapter requires a session resource stack")
        options = dict(settings.adapter_options.get(role, {}))
        model_path = settings.model_paths.get(role)
        if model_path is not None:
            options["model_path"] = str(settings.config_dir / model_path)
        adapter = factory(
            AdapterContext(
                session_id=settings.session_id,
                clock=clock,
                config_dir=settings.config_dir,
                options=options,
                resources=resources,
                model_id=role if role in MODEL_ROLES else None,
            ),
        )
        method = PORT_METHODS[role]
        if not callable(getattr(adapter, method, None)):
            raise TypeError(f"adapter {role}.{adapter_id} must implement {method}()")
        return adapter

    def select[T](role: str, builtins: Mapping[str, Callable[[], T]]) -> T:
        name = getattr(selected, role)
        build = builtins.get(name)
        return build() if build is not None else cast(T, external(role, name))

    clock = select(
        "clock",
        {
            **_builtin(ManualClock, lambda: ManualClock(settings.clock), "manual"),
            **_builtin(
                MonotonicClock, lambda: MonotonicClock(settings.clock.clock_id), "monotonic"
            ),
        },
    )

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
        return injected_models(
            source(), model_ids=MODEL_ROLES, record_calls=record_simulation_calls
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
        camera = select(
            "camera",
            _builtin(
                SyntheticCamera,
                lambda: SyntheticCamera(clock, settings.session_id),
                "synthetic",
            ),
        )

    return AdapterBindings(
        clock=clock,
        camera=camera,
        imu=(
            select(
                "imu",
                _builtin(
                    SyntheticImu,
                    lambda: SyntheticImu(clock, settings.session_id),
                    "synthetic",
                ),
            )
            if settings.imu_enabled
            else None
        ),
        speed=select("speed", _builtin(ReplayObservations, source, "synthetic", "replay")),
        models={
            role: select(
                role, _builtin(InjectedModel, lambda role=role: models()[role], "injected")
            )
            for role in MODEL_ROLES
        },
        algorithm=select(
            "algorithm",
            _builtin(
                InjectedConditionCalculator,
                lambda: InjectedConditionCalculator(
                    True, False, record_calls=record_simulation_calls
                ),
                "injected",
            ),
        ),
        deceleration_policy=select(
            "deceleration_policy",
            _builtin(
                FixedDecelerationPolicyAdapter,
                lambda: FixedDecelerationPolicyAdapter(settings.deceleration_policy),
                "fixed",
            ),
        ),
        notification=select(
            "notification",
            _builtin(MemoryNotifications, MemoryNotifications, "memory"),
        ),
        output=select(
            "output",
            {
                **_builtin(ConsoleOutput, ConsoleOutput, "console"),
                **_builtin(MemoryOutput, MemoryOutput, "memory"),
            },
        ),
        evidence=select(
            "evidence",
            {
                **_builtin(MemoryEvidence, MemoryEvidence, "memory"),
                **_builtin(DiscardEvidence, DiscardEvidence, "none"),
            },
        ),
    )
