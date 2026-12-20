"""Compare CPU FP32 outputs on the held-out windows listed by the model package."""
import csv
import json
import math
import sys
from pathlib import Path

import cv2
import onnxruntime as ort
from PIL import Image

from dilemma_zone.adapters.outbound.common.onnx_bundle import load_model_helper
from dilemma_zone.adapters.outbound.speed.temporal_tidl import TemporalStages

ort.disable_telemetry_events()
root = Path("models/speed")
helper = load_model_helper(root / "nuimages_l1_onnx_utils.py")
options = ort.SessionOptions()
options.intra_op_num_threads = 2
options.add_session_config_entry("session.intra_op.allow_spinning", "0")


def session(path):
    return ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])


ref = session(root / "model/nuimages-l1.onnx")
stage = root / "temporal/model/flexinet-stages.onnx"
stages = TemporalStages(session(stage), stage.with_suffix(".npz"))
windows = json.loads((root / "model/nuimages-l1-j721e.json").read_text())["validation"]["windows"]
writer = csv.writer(sys.stdout, lineterminator="\n")
writer.writerow(("video", "window_start_s", "original_cpu_mps", "stages_cpu_mps", "abs_diff_mps"))
for clip in sorted({label.split(":")[0] for label in windows}):
    cap = cv2.VideoCapture(str(Path("fixtures/video") / clip))
    if not cap.isOpened():
        raise RuntimeError(clip)
    fps = cap.get(cv2.CAP_PROP_FPS)
    samples = []
    n = 0
    while cap.grab():
        if n >= math.ceil(len(samples) * fps / 2):
            ok, frame = cap.retrieve()
            if not ok:
                raise RuntimeError(f"{clip} frame {n}")
            samples.append(helper.prepare_sample(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))))
        n += 1
    cap.release()
    for label in windows:
        name, seconds = label.split(":")
        if name != clip:
            continue
        t = float(seconds.removesuffix("s"))
        start = round(2 * t)
        tensor = helper.prepare_input(samples[start:start + 13])
        original = ref.run(None, {"input": tensor})[0].item()
        converted = stages.predict(tensor).item()
        writer.writerow((name, t, original, converted, abs(original - converted)))
