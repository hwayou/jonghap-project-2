"""TIDL을 사용하는 영상 속도 입력원. 모델 경로가 비어 있으면 센서 모드를 사용한다."""

from dilemma_zone.adapter_plugins import AdapterContext
from dilemma_zone.application.ports.speed.port import ReadSpeedObservationPort

from . import onnx


def build(context: AdapterContext) -> ReadSpeedObservationPort:
    return onnx.build(context, backend="tidl")
