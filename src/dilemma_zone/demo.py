"""PYTHONPATH=src python3 -B -m dilemma_zone.demo: 시험값으로 네 조합의 전체 흐름 실행."""

import json

from dilemma_zone.adapters.simulation import (
    InjectedDecisionAlgorithm,
    ManualClock,
    MemoryEvidence,
    MemoryNotifications,
    MemoryOutput,
    ReplayObservations,
    synthetic_observations,
)
from dilemma_zone.application.collection import CollectDrivingStateService
from dilemma_zone.application.delivery import (
    DeliverNotificationService,
    OutputDrivingStateService,
)
from dilemma_zone.application.evaluation import EvaluateDrivingStateService
from dilemma_zone.application.models import (
    DeliveryPolicy,
    DilemmaParameters,
    TimePoint,
    ValidationPolicy,
)
from dilemma_zone.application.viewmodel import ViewModelStore
from dilemma_zone.domain.notification import NotificationPolicy


def main() -> None:
    clock = ManualClock(TimePoint(clock_id="test-clock", ns=2_000_000_000))
    sources = ReplayObservations(synthetic_observations(clock.now()))
    store = ViewModelStore("test-session")
    evidence = MemoryEvidence()
    notifications = MemoryNotifications()
    display = MemoryOutput()
    algorithm = InjectedDecisionAlgorithm(True, False)
    collector = CollectDrivingStateService(
        store=store,
        clock=clock,
        direction=sources,
        speed=sources,
        signal=sources,
        motion=sources,
        timing=sources,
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
    collector.collect()
    for can_stop, can_pass in (
        (True, False),
        (False, True),
        (True, True),
        (False, False),
    ):
        algorithm.can_stop, algorithm.can_pass = can_stop, can_pass
        state = evaluator.evaluate()
        receipt = notifier.deliver()
        output.output()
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
