"""Console implementation of the application's output port."""

import json

from dilemma_zone.application.contracts import OutputRequest


class ConsoleOutput:
    def output(self, request: OutputRequest) -> None:
        state = request.snapshot
        assessment = request.current_assessment
        result = assessment.result if assessment is not None else None
        policy = (
            assessment.request.deceleration_policy
            if assessment is not None and assessment.request is not None
            else None
        )
        speed = state.hardware.speed
        receipt = state.notification_delivery
        print(
            json.dumps(
                {
                    "origin": speed.meta.origin if speed is not None else None,
                    "algorithm": result.algorithm_version
                    if result is not None
                    else None,
                    "can_stop": result.can_stop if result is not None else None,
                    "can_pass": result.can_pass if result is not None else None,
                    "deceleration_policy": {
                        "version": policy.version,
                        "source": policy.source,
                        "applicability": policy.applicability,
                        "deceleration_mps2": policy.deceleration_mps2,
                    }
                    if policy is not None
                    else None,
                    "judgement": assessment.judgement
                    if assessment is not None
                    else None,
                    "notification": assessment.notification
                    if assessment is not None
                    else None,
                    "delivered": receipt.success if receipt is not None else False,
                }
            )
        )
