"""PYTHONPATH=src python3 -B -m dilemma_zone.bootstrap: 시험값으로 네 조합의 전체 흐름 실행."""

import json

from dilemma_zone.adapters.inbound.runtime import DrivingRuntime
from dilemma_zone.adapters.simulation import (
    InjectedDecisionAlgorithm,
    ManualClock,
    MemoryEvidence,
    MemoryNotifications,
    MemoryOutput,
    ReplayObservations,
    SyntheticSensorInputs,
    injected_models,
    synthetic_observations,
)
from dilemma_zone.application.contracts import (
    DeliveryPolicy,
    DilemmaParameters,
    TimePoint,
    ValidationPolicy,
)
from dilemma_zone.application.input_buffer import InputBuffer
from dilemma_zone.application.state import DrivingStateStore
from dilemma_zone.application.use_cases.collect_hardware import CollectHardwareService
from dilemma_zone.application.use_cases.deliver_notification import (
    DeliverNotificationService,
)
from dilemma_zone.application.use_cases.evaluate_driving_state import (
    EvaluateDrivingStateService,
)
from dilemma_zone.application.use_cases.infer_models import InferModelsService
from dilemma_zone.application.use_cases.output_driving_state import (
    OutputDrivingStateService,
)
from dilemma_zone.domain.notification_policy import NotificationPolicy


def main() -> None:
    clock = ManualClock(TimePoint(clock_id="test-clock", ns=2_000_000_000))
    sources = ReplayObservations(synthetic_observations(clock.now()))
    store = DrivingStateStore("test-session")
    evidence = MemoryEvidence()
    notifications = MemoryNotifications()
    display = MemoryOutput()
    algorithm = InjectedDecisionAlgorithm(True, False)
    models = injected_models(sources)
    buffer = InputBuffer(
        session_id="test-session",
        clock_id=clock.now().clock_id,
        model_ids=tuple(models),
        max_frames=8,
        max_imu_samples=64,
        max_in_flight=2,
        imu_window_ns=100_000_000,
    )
    collector = CollectHardwareService(
        store=store,
        buffer=buffer,
        clock=clock,
        inputs=SyntheticSensorInputs(clock, "test-session"),
        speed=sources,
        evidence=evidence,
    )
    inferencer = InferModelsService(
        store=store,
        buffer=buffer,
        clock=clock,
        models=models,
        evidence=evidence,
    )
    evaluator = EvaluateDrivingStateService(
        store=store,
        clock=clock,
        algorithm=algorithm,
        notification_policy=NotificationPolicy(),
        validation=ValidationPolicy(
            max_age_ns=5_000_000_000,
            max_skew_ns=500_000_000,
            recovery_window_ns=1_000_000_000,
            require_arrival_time=True,
            require_acceleration=False,
        ),
        parameters=DilemmaParameters(
            version="test-settings-v1",
            source="synthetic test fixture",
            reaction_time_s=1.0,
            deceleration_mps2=3.0,
            time_margin_s=0.2,
            distance_margin_m=1.0,
        ),
        evidence=evidence,
    )
    notifier = DeliverNotificationService(
        store=store,
        clock=clock,
        notification=notifications,
        policy=DeliveryPolicy(repeat_interval_ns=None),
        evidence=evidence,
    )
    output = OutputDrivingStateService(
        store=store, clock=clock, output=display, evidence=evidence
    )
    runtime = DrivingRuntime(
        collector=collector,
        inferencer=inferencer,
        evaluator=evaluator,
        notifier=notifier,
        output=output,
    )
    for can_stop, can_pass in (
        (True, False),
        (False, True),
        (True, True),
        (False, False),
    ):
        algorithm.can_stop, algorithm.can_pass = can_stop, can_pass
        runtime.run_once()
        state = store.snapshot()
        receipt = state.notification_delivery
        assert state.assessment is not None
        print(
            json.dumps(
                {
                    "origin": "synthetic",
                    "algorithm": "injected-test-v1",
                    "can_stop": can_stop,
                    "can_pass": can_pass,
                    "judgement": state.assessment.judgement,
                    "notification": state.assessment.notification,
                    "delivered": receipt.success if receipt is not None else False,
                }
            )
        )


if __name__ == "__main__":
    main()
