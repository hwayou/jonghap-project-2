"""GUI 세션과 HUD 렌더러가 공유하는 화면 표시 계약."""

from typing import Protocol

from dilemma_zone.application.driving_state import DrivingState


class HudDisplayPort(Protocol):
    """GUI 세션이 전달한 주행상태 스냅샷을 화면에 표시한다."""

    def render(self, state: DrivingState) -> None: ...
