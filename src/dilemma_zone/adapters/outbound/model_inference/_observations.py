"""인식 결과의 대상과 관측 출처를 식별한다."""

from dataclasses import replace
from pathlib import Path

from dilemma_zone.application.ports.common.dto import ObservationMeta


def approach_id(frame: ObservationMeta) -> str:
    if frame.provider_id == "video-file" and frame.configuration_id:
        return Path(frame.configuration_id).stem
    return frame.session_id


def observation_meta(
    frame: ObservationMeta,
    field: str,
    provider: str,
    target: str | None,
) -> ObservationMeta:
    return replace(
        frame,
        record_id=f"{frame.record_id}:{field}",
        provider_id=provider,
        target_id=target,
    )
