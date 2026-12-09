import unittest
from importlib import import_module
from importlib.util import find_spec
from pathlib import Path

from dilemma_zone.adapters.outbound.speed.temporal_tidl import TemporalStages


@unittest.skipUnless(
    find_spec("numpy") and find_spec("onnxruntime"), "requires CPU inference"
)
class TemporalSpeedTests(unittest.TestCase):
    def test_time_padding_gate_and_regression_match_original_window(self) -> None:
        np = import_module("numpy")
        ort = import_module("onnxruntime")
        ort.disable_telemetry_events()
        root = Path(__file__).resolve().parents[1] / "models" / "speed"
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")

        def session(path):
            return ort.InferenceSession(
                str(path), sess_options=options, providers=["CPUExecutionProvider"]
            )

        path = root / "temporal" / "model" / "flexinet-stages.onnx"
        optimized = TemporalStages(session(path), path.with_suffix(".npz"))
        reference = session(root / "model" / "nuimages-l1.onnx")
        # 다른 시작·끝 프레임으로 반복해 이전 구간의 시간 패딩이 섞이지 않는지도 확인한다.
        stream = (
            np.random.default_rng(42).uniform(-1, 1, (14, 1, 64, 64)).astype(np.float32)
        )
        for start in (0, 1):
            tensor = stream[None, start : start + 13]
            expected = reference.run(None, {"input": tensor})[0].item()
            self.assertAlmostEqual(
                optimized.predict(tensor).item(), expected, delta=2e-4
            )
