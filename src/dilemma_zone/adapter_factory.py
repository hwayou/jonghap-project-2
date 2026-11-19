"""시작 설정에 따라 각 포트의 어댑터를 선택한다."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import cache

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

from .adapters.outbound.console import ConsoleOutput
from .adapters.outbound.deceleration import FixedDecelerationPolicyAdapter
from .adapters.simulation import (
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


def build_adapters(settings: Settings) -> AdapterBindings:
    """설정에서 지정한 어댑터를 생성한다. 지원하지 않는 이름이면 ValueError를 일으킨다."""
    selected = settings.adapters
    clock: ClockPort = _select(
        "clock", selected.clock, {"manual": lambda: ManualClock(settings.clock)}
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
        return injected_models(source())

    output_factories: Mapping[str, Callable[[], OutputPort]] = {
        "memory": MemoryOutput,
        "console": ConsoleOutput,
    }
    return AdapterBindings(
        clock=clock,
        camera=_select(
            "camera",
            selected.camera,
            {
                "synthetic": lambda: SyntheticCamera(clock, settings.session_id),
            },
        ),
        imu=(
            _select(
                "imu",
                selected.imu,
                {"synthetic": lambda: SyntheticImu(clock, settings.session_id)},
            )
            if settings.imu_enabled
            else None
        ),
        speed=_select("speed", selected.speed, {"replay": source}),
        models={
            "model-1": _select(
                "model_1",
                selected.model_1,
                {
                    "injected": lambda: models()["model-1"],
                },
            ),
            "model-2": _select(
                "model_2",
                selected.model_2,
                {
                    "injected": lambda: models()["model-2"],
                },
            ),
        },
        algorithm=_select(
            "algorithm",
            selected.algorithm,
            {
                "injected": lambda: InjectedConditionCalculator(True, False),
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
        evidence=_select("evidence", selected.evidence, {"memory": MemoryEvidence}),
    )
