# 보드 및 녹화 재생 검증 자료

| 경로 | 버전과 구성 |
| --- | --- |
| `models/traffic/` | 신호등 상태 검출 v2 best28. `model/`에 ONNX와 모델 정보, 패키지 루트에 전·후처리 파일, `artifacts/`에 전달받은 기본 TIDL 산출물 |
| `models/stopline/` | 정지선·횡단보도 분할 v2 best15 INT8 혼합 r2. `model/`에 ONNX와 모델 정보, 패키지 루트에 전·후처리 파일과 모델 설정, `artifacts/`에 기본 TIDL 산출물 |
| `fixtures/video/sample01.mp4` | 시연에서 사용한 원본 영상 |

두 모델의 기본 TIDL 산출물은 제공 기록상 `edgeai-tidl-tools 11_00_06_00`에서 생성됐습니다. 보드에서 사용할 때는 연결하는 어댑터의 설정에 해당 모델의 ONNX와 `artifacts/` 경로를 지정합니다. 카메라 대신 파일을 읽는 어댑터에는 `fixtures/video/sample01.mp4`를 지정합니다.

저장소 루트에서 원본과 파일이 일치하는지 확인할 수 있습니다.

```bash
sha256sum --check models/SHA256SUMS
```

## 녹화용 속도 모델

FlexiNet nuImages L1 ONNX의 로컬 경로는 `.local-models/flexinet/nuimages-l1.onnx`입니다. 녹화 재생에 속도 추정이 필요한 경우 [공식 저장소의 고정 버전 ONNX](https://raw.githubusercontent.com/Geekgineer/FlexiNet/e25127f6912733213d46881d1139c9632e2f0114/onnx_export/exported_models/checkpoint_epoch_100_nuimage_L1_best.onnx)를 받아 사용합니다.

SHA-256은 `819ca9c9be266c36074889074e096cf6f464f06a710e63f78e5ca9f01ae75e43`입니다.
