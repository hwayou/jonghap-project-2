# 모델과 실행 환경

[처음으로](../README.md) · [데스크톱](../configs/desktop.toml) · [보드](../configs/board.toml)

| 역할 | 모델·입력 | 앱에서 사용하는 결과 |
| --- | --- | --- |
| [신호등 검출](traffic/model/traffic_v2_yolox_nano_lite_960x416.json) | TI YOLOX-nano-lite, 960×416 BGR | 7개 클래스의 검출 상자와 점수에서 직진 대상 신호의 상태를 추적한다. |
| [노면 분할](stopline/model/stopline71621_mnv2_deeplabv3lite_960x416.json) | MobileNetV2 기반 DeepLabV3+, 960×416 RGB | 배경·정지선·횡단보도 마스크에서 정지선 위치를 찾고 거리 추정에 사용한다. |
| [영상 속도 추정](speed/nuimages_l1_onnx_utils.py) | FlexiNet nuImages L1, 64×64 흑백 13장 | 0.5초 간격으로 모은 6초 구간의 중앙 프레임 속도(m/s)를 추정한다. |

## 패키지 구성

각 모델의 `model/`에 ONNX, `artifacts/`에 TI 가속기용 산출물, 상위 폴더에 입출력 변환 코드를 둔다. ONNX와 TIDL 산출물은 같은 모델 버전을 사용해야 한다. [세션 생성 코드](../src/dilemma_zone/adapters/outbound/common/onnx_bundle.py)는 TIDL 실행 공급자와 산출물을 확인한다.

- **PC 재생**은 원본 FlexiNet과 두 인식 모델을 ONNX Runtime의 CPU 공급자로 실행한다.
- **보드 기본 구성**은 신호등·정지선만 TIDL로 실행한다. 속도는 D435i의 가속도를 적분해 추정한다.
- **속도 가속 실험**에는 [J721E 변환](speed/build_tidl.py)과 [시간 합성곱 변환](speed/temporal/build.py)을 사용했다. [비교 자료](../docs/evaluation/inference-optimization/temporal-speed/windows.csv)는 같은 입력에서 두 그래프의 출력 차이를 측정했다.

## 출처와 이용 조건

신호등과 정지선 모델의 체크포인트, 전처리 규칙, 클래스는 표에 연결한 JSON에 기록되어 있다. 정지선 모델은 AI Hub 71621의 TS 부분을 사용했다. 학습 데이터 원본은 이 폴더에 포함하지 않는다.

영상 속도 모델의 출처는 [Geekgineer/FlexiNet](https://github.com/Geekgineer/FlexiNet/tree/e25127f6912733213d46881d1139c9632e2f0114)이다. [원본 ONNX](https://github.com/Geekgineer/FlexiNet/blob/e25127f6912733213d46881d1139c9632e2f0114/onnx_export/exported_models/checkpoint_epoch_100_nuimage_L1_best.onnx)와 [원 프로젝트의 라이선스 전문](speed/LICENSE.FlexiNet)을 함께 기록한다. 저장소 루트에서 원본 파일을 확인할 수 있다.

```bash
echo '819ca9c9be266c36074889074e096cf6f464f06a710e63f78e5ca9f01ae75e43  models/speed/model/nuimages-l1.onnx' | sha256sum --check
```

모델, 학습 데이터, 샘플 영상의 출처와 이용 조건은 각각 다르다. FlexiNet 라이선스는 해당 외부 프로젝트의 자료다. 이 저장소 전체에 적용하는 별도 라이선스는 지정하지 않았다.
