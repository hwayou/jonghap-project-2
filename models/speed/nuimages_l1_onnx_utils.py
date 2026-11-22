"""FlexiNet nuImages L1의 2 Hz RGB 영상 구간과 ONNX 속력 출력을 변환한다."""

import numpy as np
from PIL import Image


def prepare_sample(image):
    """RGB PIL 이미지 하나를 float32 [64, 64] 표본으로 변환한다."""
    gray = image.convert("L").resize((64, 64), Image.Resampling.BILINEAR)
    return np.asarray(gray, dtype=np.float32) / 127.5 - 1


def prepare_input(samples):
    """시간 순서대로 전처리한 13장을 [1, 13, 1, 64, 64]로 묶는다."""
    return np.stack(samples)[None, :, None]


def decode(output):
    """가운데 프레임의 속력(m/s)을 반환한다."""
    return float(output.item())
