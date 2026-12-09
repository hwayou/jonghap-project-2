"""연결을 기다리는 추론 역할을 판단불가 근거로 알린다."""

from dilemma_zone.adapter_plugins import AdapterContext
from dilemma_zone.application.ports.model_inference.dto import ModelInput, ModelResult


class UnavailableModel:
    def __init__(self, context: AdapterContext) -> None:
        self._role = context.model_id

    def infer(self, model_input: ModelInput) -> ModelResult:
        raise RuntimeError(f"{self._role} 모델 어댑터가 연결되지 않았습니다")
