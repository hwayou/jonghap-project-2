"""71621 정지선·횡단보도 모델(960x416, 3클래스)의 배포용 전처리/후처리.

학습 기준 함수(preprocess)는 PIL 양선형, 앱의 CPU·TIDL 어댑터는 OpenCV INTER_AREA로 축소한다.
두 경로의 크롭·패딩·정규화 규칙:
  1920x1080 RGB -> crop x320~1600, y536~1080 -> 0.75배 축소(960x408)
  -> 960x416 캔버스 왼쪽 위에 붙임, 아래 8px 는 RGB(128,128,128) 패딩
  -> RGB/255 -> ImageNet mean/std -> NCHW float32
출력 logits [1,3,416,960]: 0 배경 / 1 정지선 / 2 횡단보도.
원본 좌표: x_원본 = x_입력/0.75 + 320, y_원본 = y_입력/0.75 + 536
"""
import numpy as np
from PIL import Image

try:
    from dilemma_zone import _neon
except ImportError:
    _neon = None

ORIGINAL_WH = (1920, 1080)
CROP_XYXY = (320, 536, 1600, 1080)
SCALE = 0.75
INPUT_WH = (960, 416)
CONTENT_WH = (round((CROP_XYXY[2] - CROP_XYXY[0]) * SCALE), round((CROP_XYXY[3] - CROP_XYXY[1]) * SCALE))  # 960x408
PAD_RGB = (128, 128, 128)
NUM_CLASSES = 3
CLASS_NAMES = ['background', 'stop_line', 'crosswalk']
MEAN = np.array([.485, .456, .406], dtype=np.float32)
STD = np.array([.229, .224, .225], dtype=np.float32)


def prepared_tensor(canvas):
    """이미 960x416 으로 만든 캔버스를 모델 입력 텐서로."""
    if canvas.size != INPUT_WH:
        raise ValueError(f'Expected a prepared {INPUT_WH[0]}x{INPUT_WH[1]} RGB canvas, got {canvas.size}')
    array = np.asarray(canvas.convert('RGB'), dtype=np.float32) / np.float32(255.)
    return np.ascontiguousarray(((array - MEAN) / STD).transpose(2, 0, 1)[None], dtype=np.float32)


def make_canvas(image):
    """1920x1080 원본 -> 960x416 캔버스 (학습 전처리와 동일)."""
    if image.getexif().get(274, 1) != 1:
        raise ValueError('Apply and account for EXIF orientation before inference')
    rgb = image.convert('RGB')
    if rgb.size != ORIGINAL_WH:
        raise ValueError(f'Expected a {ORIGINAL_WH[0]}x{ORIGINAL_WH[1]} front-camera frame, got {rgb.size}; '
                         'the fixed crop was chosen for this camera geometry')
    canvas = Image.new('RGB', INPUT_WH, PAD_RGB)
    canvas.paste(rgb.crop(CROP_XYXY).resize(CONTENT_WH, Image.Resampling.BILINEAR), (0, 0))
    return canvas


def preprocess(image):
    canvas = make_canvas(image)
    return prepared_tensor(canvas), canvas


def class_mask(logits):
    """logits -> 패딩을 뺀 입력 좌표 클래스 마스크 [408,960] uint8."""
    if logits.shape != (1, NUM_CLASSES, INPUT_WH[1], INPUT_WH[0]):
        raise ValueError(f'Expected finite [1,{NUM_CLASSES},{INPUT_WH[1]},{INPUT_WH[0]}] logits')
    if (_neon is not None and logits.dtype == np.float32
            and logits.flags.c_contiguous and logits.flags.aligned):
        classes = np.empty(CONTENT_WH[::-1], dtype=np.uint8)
        _neon.class_mask(logits, classes)
        return classes
    if not np.isfinite(logits).all():
        raise ValueError(f'Expected finite [1,{NUM_CLASSES},{INPUT_WH[1]},{INPUT_WH[0]}] logits')
    background, stop_line, crosswalk = logits[0, :, :CONTENT_WH[1], :CONTENT_WH[0]]
    # 동점이면 argmax와 같이 먼저 나온 클래스 번호를 유지한다.
    classes = (stop_line > background).astype(np.uint8)
    np.copyto(classes, np.uint8(2), where=crosswalk > np.maximum(background, stop_line))
    return classes


def to_original(mask):
    """입력 좌표 마스크 [408,960] -> 원본 1920x1080 마스크 (크롭 밖은 0)."""
    x0, y0, x1, y1 = CROP_XYXY
    full = np.zeros((ORIGINAL_WH[1], ORIGINAL_WH[0]), dtype=np.uint8)
    full[y0:y1, x0:x1] = np.asarray(Image.fromarray(mask).resize((x1 - x0, y1 - y0), Image.Resampling.NEAREST))
    return full


def postprocess(logits):
    return to_original(class_mask(logits))
