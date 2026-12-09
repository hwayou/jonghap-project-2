"""현재 판정과 알림 전달 결과를 JSON 한 줄로 출력한다."""

import json

from dilemma_zone.adapter_plugins import AdapterContext
from dilemma_zone.application.ports.output.dto import OutputRequest
from dilemma_zone.application.ports.speed.dto import FilteredSpeed


class ConsoleOutput:
    def output(self, request: OutputRequest) -> None:
        state = request.snapshot
        decision = request.current_decision
        result = decision.result if decision is not None else None
        policy = (
            decision.request.deceleration_policy
            if decision is not None and decision.request is not None
            else None
        )
        speed = state.speed
        receipt = state.notification_delivery
        print(
            json.dumps(
                {
                    "intersection_passed": state.intersection.passed,
                    "origin": speed.meta.origin if speed is not None else None,
                    "speed_mps": speed.value if speed is not None else None,
                    "speed_provider": speed.meta.provider_id if speed is not None else None,
                    "speed_issues": [issue.code for issue in speed.issues] if speed else [],
                    "speed_filter": {
                        "provider": speed.meta.provider_id,
                        "updated_ns": speed.meta.received_at.ns,
                        "source_ns": speed.meta.source_at.ns,
                        "anchor_id": speed.visual_anchor.record_id,
                        "anchor_source_ns": speed.visual_anchor.source_at.ns,
                        "variance_m2_s2": speed.variance_m2_s2,
                        "issues": [issue.code for issue in speed.issues],
                    }
                    if isinstance(speed, FilteredSpeed)
                    else None,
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
                    "judgement": decision.judgement if decision is not None else None,
                    "judgement_issues": [
                        {"code": issue.code, "detail": issue.detail}
                        for issue in decision.issues
                    ]
                    if decision is not None
                    else [],
                    "notification": decision.notification
                    if decision is not None
                    else None,
                    "delivered": receipt.success if receipt is not None else False,
                    "recording_issue": {
                        "code": state.recording_issue.code,
                        "detail": state.recording_issue.detail,
                    }
                    if state.recording_issue is not None
                    else None,
                    "models": [
                        {
                            "model_id": model.model_id,
                            "version": model.model_version,
                            "frame_id": model.frame_id,
                            "input_at_ns": model.input_at.ns,
                        }
                        for model in state.perception.results
                    ],
                    "inference_issues": [
                        {"code": issue.code, "detail": issue.detail}
                        for issue in state.perception.issues
                    ],
                }
            )
        )


def build(context: AdapterContext) -> ConsoleOutput:
    return ConsoleOutput()
