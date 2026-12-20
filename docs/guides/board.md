# TDA4VM SK에서 실행하기

[처음으로](../../README.md) · [보드 설정](../../configs/board.toml) · [주행 기록 가이드](road-test.md)

## 준비

- TI SK-TDA4VM, Intel RealSense D435i, HDMI 디스플레이를 연결한다. 보드 설정은 카메라의 RGB 영상과 가속도를 사용하며 깊이 스트림은 꺼져 있다.
- 보드 SDK와 호환되는 Python 3.12 이상, TI ONNX Runtime, NumPy, Pillow, OpenCV, pyrealsense2가 필요하다. 화면 출력에는 PyGObject와 GStreamer의 `appsrc`, `kmssink`가 필요하다. 백그라운드 실행에는 systemd 서비스와 CPU 제한을 설정할 권한이 필요하다.
- 보드의 TI ONNX Runtime을 유지한다. 데스크톱용 `cpu-inference` 설치 명령은 일반 ONNX Runtime을 설치한다. [TI 실행 예제](https://github.com/TexasInstruments/edgeai-tidl-tools/blob/11_00_06_00/examples/osrt_python/ort/onnxrt_ep.py)를 함께 참고한다.

코드와 `models/`를 포함한 저장소 루트에서 실행한다. SDK의 시스템 Python에 패키지가 설치된 경우 다음과 같이 준비한다.

```bash
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
python -c 'import cv2, gi, numpy, PIL, pyrealsense2, onnxruntime as ort; print(ort.get_available_providers())'
gst-inspect-1.0 kmssink
```

공급자 목록에 `TIDLExecutionProvider`가 있어야 한다. AArch64 Linux에서 네이티브 전처리 확장을 사용하려면 컴파일러와 Python 개발 헤더, setuptools를 준비하고 `python -m pip install --no-deps -e .`로 설치한다. `python -c 'from dilemma_zone import _neon'`으로 빌드를 확인할 수 있다.

## 정차 상태에서 점검

보드 설정은 15 Hz로 카메라를 조회한다. 신호등·정지선은 TIDL, 속도는 IMU 적분, 화면은 KMS를 사용한다. 기본 설정은 카메라 영상을 180도 회전한다. 장착 방향과 가속도 전방 축을 먼저 확인한다.

```bash
./run start --check
./run status --check
./run mark --check check
./run stop --check
```

`READY`가 출력된 뒤 상태와 표식을 확인한다. 정차 점검은 `live_check`로 분류하며 첫 실차 시험의 전체 IMU 기록을 소모하지 않는다. 서비스가 준비되지 않으면 `journalctl -u dilemma-road.service`에서 원인을 확인한다.

## 전경 실행과 문제 진단

서비스가 중지된 상태에서 다음 명령으로 화면을 생략하고 짧게 점검할 수 있다. 보드의 카메라와 가속기, CPU 제한은 계속 사용한다.

```bash
./run --config configs/board.toml --live-check --no-window --frames 24 --stats
```

| 증상 | 확인할 내용 |
| --- | --- |
| 카메라가 열리지 않음 | USB 연결, 다른 프로세스의 카메라 사용 여부, 지원하는 RGB·가속도 프로필 |
| TIDL 초기화 실패 | TI 제공 런타임과 각 모델의 ONNX·`artifacts/` 조합 |
| 화면 출력 실패 | HDMI 연결, KMS 장치 사용 권한과 점유 여부, GStreamer 플러그인 |
| 서비스가 준비되지 않음 | 초기 정차 보정, 두 모델의 첫 결과, 주행 로그 폴더 쓰기 권한 |

v1 릴리스 당시 보드에서는 저장 영상 24프레임의 TIDL 추론과 KMS 출력을 점검했다. 배포 시점에는 RealSense가 인식되지 않아 해당 구성의 실카메라 초기 보정은 확인하지 못했다. [v1 기록](https://github.com/hwayou/jonghap-project-2/releases/tag/v1)
