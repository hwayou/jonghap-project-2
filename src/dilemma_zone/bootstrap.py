"""Load settings, select adapters, compose the application, and run one cycle."""

from dataclasses import dataclass

from dilemma_zone.application.state_store import DrivingStateStore

from .adapter_factory import AdapterBindings, build_adapters
from .adapters.inbound.runtime import DrivingRuntime
from .application.inference_input_buffer import InferenceInputBuffer
from .application.use_cases.collect_hardware import CollectHardwareService
from .application.use_cases.decide_dilemma_zone import DilemmaZoneDecisionService
from .application.use_cases.deliver_notification import DeliverNotificationService
from .application.use_cases.infer_models import InferModelsService
from .application.use_cases.output_driving_state import OutputDrivingStateService
from .domain.notification_policy import NotificationPolicy
from .settings import Settings, load_settings


def main() -> None:
    settings = load_settings()
    adapters = build_adapters(settings)
    app = build_application(adapters, settings)
    run_application(app)


@dataclass(frozen=True, slots=True, kw_only=True)
class Application:
    """조립한 앱의 실행 진입점과 공유 상태 저장소를 보관한다.

    Attributes:

        [실행 진입점]
        runtime: 유스케이스 호출을 담당하는 런타임

        [데이터 보관]
        store:   주행상태 및 판정결과 저장소
    """

    runtime: DrivingRuntime
    store: DrivingStateStore


def build_application(adapters: AdapterBindings, settings: Settings) -> Application:
    # Shared state and inputs: every use case receives the same instances.
    store = DrivingStateStore(settings.session_id)
    inference_input_buffer = InferenceInputBuffer(
        session_id=settings.session_id,
        clock_id=adapters.clock.now().clock_id,
        model_ids=tuple(adapters.models),
        max_frames=settings.buffer.max_frames,
        max_imu_samples=settings.buffer.max_imu_samples,
        max_in_flight=settings.buffer.max_in_flight,
        imu_window_ns=settings.buffer.imu_window_ns,
    )

    # Use cases: inject explicit port implementations and application policies.
    collector = CollectHardwareService(
        state_store=store,
        inference_input_buffer=inference_input_buffer,
        app_clock=adapters.clock,
        camera_reader=adapters.camera,
        imu_reader=adapters.imu,
        vehicle_speed_reader=adapters.speed,
        evidence_recorder=adapters.evidence,
    )
    inferencer = InferModelsService(
        store=store,
        inference_input_buffer=inference_input_buffer,
        clock=adapters.clock,
        models=adapters.models,
        evidence=adapters.evidence,
    )
    decider = DilemmaZoneDecisionService(
        store=store,
        clock=adapters.clock,
        algorithm=adapters.algorithm,
        deceleration_policy_reader=adapters.deceleration_policy,
        notification_policy=NotificationPolicy(),
        validation=settings.validation,
        parameters=settings.parameters,
        evidence=adapters.evidence,
    )
    notifier = DeliverNotificationService(
        store=store,
        clock=adapters.clock,
        notification=adapters.notification,
        policy=settings.delivery,
        evidence=adapters.evidence,
    )
    output = OutputDrivingStateService(
        store=store,
        clock=adapters.clock,
        output=adapters.output,
        evidence=adapters.evidence,
    )

    # Runtime: depend on inbound contracts, not on concrete adapter choices.
    runtime = DrivingRuntime(
        collector=collector,
        inferencer=inferencer,
        decider=decider,
        notifier=notifier,
        output=output,
    )
    return Application(runtime=runtime, store=store)


def run_application(app: Application) -> None:
    """Run one configured cycle; continuous device scheduling is a separate concern."""
    app.runtime.run_once()


if __name__ == "__main__":
    main()
