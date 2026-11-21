"""신호등 v2 모델(YOLOX-nano-lite, 960x416 위쪽 크롭) 전처리·후처리. numpy 만 필수(cv2 또는 PIL 중 하나 필요).

모델 입력  images  float32 [1,3,416,960]  BGR 0~255 (정규화 없음)
  원본 1920x1080 → 위쪽 y 0~832·전체 폭 자르기 → 0.5배 축소 → 960x416.
  학습 데이터는 PIL BILINEAR(축소 시 주변 픽셀 평균)로 만들었다. OpenCV 는 INTER_AREA 가 가장 비슷하다
  (INTER_LINEAR 은 2배 축소에서 픽셀을 건너뛰어 작은 신호등이 깨질 수 있으니 쓰지 말 것).
모델 출력  p8 [1,12,52,120], p16 [1,12,26,60], p32 [1,12,13,30]  (stride 8/16/32 격자, 채널 12개)
  채널 0~3 상자 회귀(dx, dy, log w, log h: stride 단위), 4 objectness 로짓, 5~11 클래스 로짓(CLASSES 순서).
후처리(학습 코드 mmdet YOLOXHead 와 같음):
  중심 = (격자 x·y + dx·dy) × stride, 폭·높이 = exp(log w·h) × stride,
  점수 = sigmoid(obj) × max sigmoid(cls), 클래스 = argmax, NMS(IoU 0.65).
  NMS 는 기본으로 클래스 구분 없이 한다(학습 코드 mmdet 은 클래스별). 같은 신호등에 '적색 0.8'·'황색 0.4' 처럼
  다른 상태 상자가 겹쳐 나오면 높은 것 하나만 남긴다. val 에서 찾는 비율은 같고 오검출이 줄어 이것으로 정했다
  (FP32 val 5,688장: 오검출 533 → 330, 황색 오검출 63 → 9).
"""
import numpy as np

CLASSES = ('red', 'yellow', 'green', 'green arrow', 'red and green arrow', 'green and green arrow', 'etc')
INPUT_WH = (960, 416)
SOURCE_WH = (1920, 1080)          # AI-Hub 카메라 원본
CROP_XYXY = (0, 0, 1920, 832)     # 원본에서 자르는 부분
SCALE = 0.5                       # 자른 그림 → 입력
STRIDES = (8, 16, 32)
OUTPUT_NAMES = ('p8', 'p16', 'p32')
NMS_IOU = 0.65


def prepare_input(frame_bgr, backend='pil'):
    """BGR uint8 프레임 → 모델 입력. 1920x1080 이 아니면 같은 비율(위쪽 832/1080)로 자른 뒤 960x416 으로 맞춘다.
    backend: 'pil'(학습과 똑같음) 또는 'cv2'(INTER_AREA). 반환: (입력 텐서, 입력 1px 이 원본 몇 px 인지(sx, sy))"""
    h, w = frame_bgr.shape[:2]
    crop_h = int(round(h * CROP_XYXY[3] / SOURCE_WH[1]))
    roi = np.ascontiguousarray(frame_bgr[:crop_h, :w])
    if backend == 'cv2':
        import cv2
        small = cv2.resize(roi, INPUT_WH, interpolation=cv2.INTER_AREA)
    else:
        from PIL import Image
        small = np.asarray(Image.fromarray(roi[..., ::-1]).resize(INPUT_WH, Image.BILINEAR))[..., ::-1]
    x = np.ascontiguousarray(small.transpose(2, 0, 1)[None], dtype=np.float32)
    return x, (w / INPUT_WH[0], crop_h / INPUT_WH[1])


def _priors():
    out = []
    for s in STRIDES:
        gw, gh = INPUT_WH[0] // s, INPUT_WH[1] // s
        yy, xx = np.meshgrid(np.arange(gh, dtype=np.float32), np.arange(gw, dtype=np.float32), indexing='ij')
        out.append(np.stack([xx.ravel() * s, yy.ravel() * s, np.full(gw * gh, s, np.float32)], 1))
    return np.concatenate(out)


PRIORS = _priors()  # [8190, 3] (x, y, stride), 출력 펼친 순서와 같음


def _sigmoid(v):
    return 1.0 / (1.0 + np.exp(-v))


def flatten_outputs(outputs):
    """[p8, p16, p32] (각 [1,12,H,W]) → [8190, 12]"""
    return np.concatenate([np.asarray(o, dtype=np.float32)[0].reshape(12, -1).T for o in outputs])


def nms(boxes, scores, iou=NMS_IOU):
    order = scores.argsort()[::-1]; keep = []
    while len(order):
        i = int(order[0]); keep.append(i)
        if len(order) == 1:
            break
        rest = order[1:]
        lt = np.maximum(boxes[i, :2], boxes[rest, :2]); rb = np.minimum(boxes[i, 2:], boxes[rest, 2:])
        inter = np.maximum(rb - lt, 0).prod(axis=1)
        ai = np.maximum(boxes[i, 2:] - boxes[i, :2], 0).prod()
        ar = np.maximum(boxes[rest, 2:] - boxes[rest, :2], 0).prod(axis=1)
        order = rest[inter / np.maximum(ai + ar - inter, 1e-10) <= iou]
    return keep


def decode(outputs, score_thr=0.3, iou=NMS_IOU, agnostic=True):
    """모델 출력 → (상자 xyxy [N,4] 입력 960x416 좌표, 점수 [N], 클래스 번호 [N]). 점수 높은 순.
    agnostic=True(기본): 클래스 구분 없이 NMS. False: 학습 코드(mmdet)와 같은 클래스별 NMS."""
    raw = flatten_outputs(outputs)
    cls = _sigmoid(raw[:, 5:]); obj = _sigmoid(raw[:, 4])
    labels = cls.argmax(1); scores = cls.max(1) * obj
    m = scores >= score_thr
    if not m.any():
        return np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros(0, np.int64)
    p = PRIORS[m]; r = raw[m]
    cxy = r[:, :2] * p[:, 2:3] + p[:, :2]
    wh = np.exp(r[:, 2:4]) * p[:, 2:3]
    boxes = np.concatenate([cxy - wh / 2, cxy + wh / 2], 1)
    scores, labels = scores[m], labels[m]
    keep = []
    for c in ([None] if agnostic else np.unique(labels)):
        idx = np.arange(len(labels)) if c is None else np.flatnonzero(labels == c)
        keep.extend(idx[nms(boxes[idx], scores[idx], iou)])
    keep = sorted(keep, key=lambda i: -float(scores[i]))
    return boxes[keep], scores[keep], labels[keep]


def to_original(boxes, scale_xy):
    """입력 960x416 좌표 → 원본 프레임 좌표 (prepare_input 이 돌려준 scale_xy 사용, 위쪽 크롭이라 이동 없음)"""
    b = np.asarray(boxes, dtype=np.float32).copy()
    b[:, [0, 2]] *= scale_xy[0]; b[:, [1, 3]] *= scale_xy[1]
    return b
