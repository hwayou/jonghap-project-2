"""FlexiNet의 공간·시간 합성곱을 TIDL의 2차원 그래프로 실행한다."""

from collections.abc import Callable
from importlib import import_module
from pathlib import Path
from typing import Any

from dilemma_zone.adapter_plugins import AdapterContext
from dilemma_zone.application.ports.speed.port import ReadSpeedObservationPort

from ._flexinet import FlexiNetSpeed
from ._window import WindowSpeedReader
from .onnx import UnavailableSpeed


class TemporalStages:
    """13개 시점의 특성을 계산한다. 각 단계는 필요한 이웃 특성이 준비되면 시작한다."""

    def __init__(self, session: Any, weights: Path) -> None:
        self.np = import_module("numpy")
        self.session = session
        self.inputs = {}
        channels = dict(zip("abcdefg", (3, 96, 192, 384, 576, 576, 512), strict=True))
        observed = {i.name: list(i.shape) for i in session.get_inputs()}
        if observed != {key: [1, size, 64, 64] for key, size in channels.items()}:
            raise ValueError("unexpected FlexiNet temporal stage inputs")
        output_shapes = {o.name: list(o.shape) for o in session.get_outputs()}
        if output_shapes != {
            "features": [1, 864, 64, 64],
            "means": [1, 768, 1, 1],
        }:
            raise ValueError("unexpected FlexiNet temporal stage outputs")
        for name, shape in observed.items():
            self.inputs[name] = self.np.zeros(shape, self.np.float32)
        with self.np.load(weights, allow_pickle=False) as head:
            self.head = dict(head)
        # 과거 출력의 뷰는 최대 5틱 뒤의 게이트에서 다시 읽는다.
        # 8개 슬롯을 순환해 다음 실행이 아직 필요한 특성을 덮어쓰지 않게 한다.
        self.output_slots = []
        for _ in range(8):
            binding = session.io_binding()
            for name, array in self.inputs.items():
                binding.bind_cpu_input(name, array)
            features = self.np.empty(output_shapes["features"], self.np.float32)
            means = self.np.empty(output_shapes["means"], self.np.float32)
            for name, array in (("features", features), ("means", means)):
                binding.bind_output(name, "cpu", 0, array.dtype, array.shape, array.ctypes.data)
            self.output_slots.append((binding, features, means))

    def predict(self, tensor: Any) -> Any:
        np = self.np
        history: dict[str, dict[int, Any]] = {
            key: {} for key in ("a", "b", "c", "spatial", "motion", "e", "f")
        }
        deltas = np.abs(np.diff(tensor[0, :, 0], axis=0))[:, None]
        inputs = (
            ("a", dict(enumerate(deltas)), 0),
            ("b", history["a"], 2),
            ("c", history["b"], 4),
            ("d", history["c"], 6),
            ("e", history["motion"], 8),
            ("f", history["e"], 10),
        )
        outputs = (
            ("a", 0),
            ("b", 2),
            ("c", 4),
            ("spatial", 6),
            ("motion", 6),
            ("e", 8),
        )
        totals = np.zeros((3, 256), np.float64)
        # 각 시간 합성곱은 앞 단계의 t+1까지 필요하다. 마지막 게이트는 11틱 뒤에 나온다.
        for tick in range(13 + 11):
            for name, source, delay in inputs:
                t = tick - delay
                if not 0 <= t < 13:
                    continue
                # 첫 합성곱은 [t-2,t-1,t], 나머지는 [t-1,t,t+1]이다.
                start = t - (2 if name == "a" else 1)
                neighbors = self.inputs[name].reshape(3, -1, 64, 64)
                for offset, destination in enumerate(neighbors):
                    value = source.get(start + offset)
                    if value is None:
                        destination.fill(0)
                    else:
                        destination[:] = value
                source.pop(start, None)

            gate_t = tick - 11
            if 0 <= gate_t < 13:
                self.inputs["g"][0, :256] = history["spatial"].pop(gate_t)
                self.inputs["g"][0, 256:] = history["f"].pop(gate_t)[:, None, None]
            binding, features, means = self.output_slots[tick % len(self.output_slots)]
            self.session.run_with_iobinding(binding)
            parts = np.split(features[0], (32, 96, 224, 480, 672))
            for (name, delay), part in zip(outputs, parts, strict=True):
                if 0 <= tick - delay < 13:
                    history[name][tick - delay] = part
            spatial, motion, gate = means.reshape(3, 256)
            if 0 <= tick - 6 < 13:
                totals[0] += spatial
            if 0 <= tick - 10 < 13:
                history["f"][tick - 10] = motion
                totals[1] += motion
            if 0 <= gate_t < 13:
                totals[2] += gate

        spatial, motion, gate = (totals / 13).astype(np.float32)
        head = self.head
        gate = 1 / (1 + np.exp(-(head["gate_w"] @ gate + head["gate_b"])))
        fused = gate * spatial + (1 - gate) * motion
        hidden = np.maximum(head["fc0_w"] @ fused + head["fc0_b"], 0)
        return head["fc3_w"] @ hidden + head["fc3_b"]


class TemporalFlexiNet(FlexiNetSpeed):
    def _predictor(self, session: Any, path: Path) -> Callable[[Any], Any]:
        return TemporalStages(session, path.with_suffix(".npz")).predict


def build(context: AdapterContext) -> ReadSpeedObservationPort:
    if context.model_id is None:
        return UnavailableSpeed()
    return WindowSpeedReader(TemporalFlexiNet(context, backend="tidl"), context)
