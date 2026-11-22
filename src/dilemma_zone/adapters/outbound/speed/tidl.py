"""TIDL을 사용하는 영상 속도 입력원. 모델 경로가 비어 있으면 센서 모드를 사용한다."""

from dilemma_zone.adapter_plugins import AdapterContext
from dilemma_zone.application.ports.speed.port import (
    EstimateSpeedPort,
    ReadSpeedObservationPort,
)

from . import configured


def build(context: AdapterContext) -> ReadSpeedObservationPort | EstimateSpeedPort:
    return configured.build(context, backend="tidl")
