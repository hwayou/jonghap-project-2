"""한 실행에서 모델별 추론 결과를 센다. 워커 종료 후 집계한다."""

from collections.abc import Iterable
from dataclasses import dataclass


@dataclass
class InferenceCount:
    succeeded: int = 0
    failed: int = 0

    def summary(self, eligible: int) -> dict[str, int]:
        return {
            "succeeded": self.succeeded,
            "failed": self.failed,
            "skipped": eligible - self.succeeded - self.failed,
        }


class RunStats:
    def __init__(self, model_ids: Iterable[str]) -> None:
        self.models = {name: InferenceCount() for name in model_ids}
        self.speed_windows_ready = 0
        self.speed = InferenceCount()
