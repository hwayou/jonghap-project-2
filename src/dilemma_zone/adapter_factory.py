"""Select concrete adapters at startup; application services receive only ports."""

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
    """앱 조립에 필요한 아웃바운드 포트 구현체를 묶는다.

    Attributes:

        [데이터 조회]
        clock:        앱의 현재 시각
        camera:       카메라 프레임 리더
        imu:          IMU 리더
        speed:        자차 현재 속도 리더

        [추론·판정 실행]
        models:       모델 ID별 추론 실행기
        algorithm:    정지·통과 조건 판정기
        deceleration_policy: 판정에 적용할 제동 감속도 정책 제공자

        [알림·출력]
        notification: 알림 전달기
        output:       주행상태 출력기

        [처리 기록]
        evidence:     결과 및 실패 로그 기록기
    """

    clock: ClockPort
    camera: ReadCameraFramesPort
    imu: ReadImuSamplesPort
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
    selected = settings.adapters
    clock: ClockPort = _select(
        "clock", selected.clock, {"manual": lambda: ManualClock(settings.clock)}
    )

    # Lazy fixtures are shared only by the adapters that need them.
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
        imu=_select(
            "imu",
            selected.imu,
            {
                "synthetic": lambda: SyntheticImu(clock, settings.session_id),
            },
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
