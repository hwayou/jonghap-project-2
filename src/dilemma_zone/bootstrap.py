"""설정에 맞는 어댑터와 유스케이스를 연결하고 앱을 한 차례 실행한다."""

import os
import sys
from contextlib import ExitStack
from dataclasses import dataclass
from functools import partial

from dilemma_zone.application.run_stats import RunStats
from dilemma_zone.application.state_store import DrivingStateStore

from .adapter_factory import AdapterBindings, build_adapters
from .adapters.inbound.runtime.driving import DrivingRuntime
from .application.inference_input_buffer import InferenceInputBuffer
from .application.ports.speed.port import EstimateSpeedPort, ReadSpeedObservationPort
from .application.use_cases.collect_hardware import CollectHardwareService
from .application.use_cases.decide_dilemma_zone import DilemmaZoneDecisionService
from .application.use_cases.deliver_notification import DeliverNotificationService
from .application.use_cases.estimate_speed import EstimateSpeedService
from .application.use_cases.infer_models import InferModelsService
from .application.use_cases.output_driving_state import OutputDrivingStateService
from .domain.notification_policy import NotificationPolicy
from .settings import Settings, load_settings


def main() -> None:
    settings = load_settings()
    with ExitStack() as resources:
        adapters = build_adapters(settings, resources=resources)
        app = build_application(adapters, settings)
        run_application(app)


@dataclass(frozen=True, slots=True, kw_only=True)
class Application:
    """앱의 실행 진입점과 같은 세션의 주행상태 저장소를 제공한다."""

    runtime: DrivingRuntime
    store: DrivingStateStore


def build_application(
    adapters: AdapterBindings, settings: Settings, *, stats: RunStats | None = None
) -> Application:
    """주어진 어댑터와 설정을 한 세션의 앱으로 조립한다.

    1. 모든 유스케이스가 공유할 상태 저장소와 수집·추론이 공유할 입력 버퍼를 만든다.
    2. 각 유스케이스에 필요한 어댑터와 정책을 연결한다.
    3. 유스케이스를 호출할 런타임과 상태 저장소를 함께 반환한다.
    """
    if settings.imu_enabled and adapters.imu is None:
        raise ValueError("IMU is enabled but no IMU adapter was provided")

    store = DrivingStateStore(settings.session_id)
    speed_sensor = None
    speed_estimation = None
    if "speed" in settings.model_paths:
        if not isinstance(adapters.speed, EstimateSpeedPort):
            raise ValueError(
                "[models].speed selects video inference: speed must implement EstimateSpeedPort"
            )
        speed_estimation = EstimateSpeedService(
            adapters.speed, store, adapters.clock, adapters.evidence, stats
        )
    else:
        if not isinstance(adapters.speed, ReadSpeedObservationPort):
            raise ValueError("sensor mode requires a speed adapter with read_speed()")
        speed_sensor = adapters.speed
    inference_input_buffer = InferenceInputBuffer(
        session_id=settings.session_id,
        clock_id=adapters.clock.now().clock_id,
        model_ids=tuple(adapters.models),
        max_frames=settings.buffer.max_frames,
        max_imu_samples=settings.buffer.max_imu_samples,
        max_in_flight=settings.buffer.max_in_flight,
        imu_window_ns=settings.buffer.imu_window_ns,
        imu_enabled=settings.imu_enabled,
    )

    collector = CollectHardwareService(
        state_store=store,
        inference_input_buffer=inference_input_buffer,
        app_clock=adapters.clock,
        camera_reader=adapters.camera,
        imu_reader=adapters.imu if settings.imu_enabled else None,
        vehicle_speed_reader=speed_sensor,
        on_camera_frame=speed_estimation.offer
        if speed_estimation is not None
        else None,
        evidence_recorder=adapters.evidence,
    )
    configure_worker = None
    if settings.inference_worker_nice is not None:
        if not sys.platform.startswith("linux"):
            raise ValueError(
                "inference_worker_nice requires Linux per-thread scheduling"
            )
        # Linux에서 who=0은 호출한 스레드에만 적용된다.
        configure_worker = partial(
            os.setpriority, os.PRIO_PROCESS, 0, settings.inference_worker_nice
        )
    inferencer = InferModelsService(
        configure_worker=configure_worker,
        store=store,
        inference_input_buffer=inference_input_buffer,
        clock=adapters.clock,
        models=adapters.models,
        evidence=adapters.evidence,
        stats=stats,
    )
    decider = DilemmaZoneDecisionService(
        store=store,
        clock=adapters.clock,
        algorithm=adapters.algorithm,
        deceleration_value_reader=adapters.deceleration,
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

    runtime = DrivingRuntime(
        configure_speed_worker=configure_worker,
        store=store,
        max_in_flight=settings.buffer.max_in_flight,
        collector=collector,
        inferencer=inferencer,
        decider=decider,
        notifier=notifier,
        output=output,
        speed_estimation=speed_estimation,
    )
    return Application(runtime=runtime, store=store)


def run_application(app: Application) -> None:
    """설정한 앱의 수집부터 출력까지 한 차례 실행한다."""
    app.runtime.run_once()


if __name__ == "__main__":
    main()
