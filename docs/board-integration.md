# 보드 실행 및 어댑터 연결

## 디스플레이 없이 확인

Linux의 Python 3.12 이상에서 저장소 루트의 `./run`을 실행합니다. [config.toml](../config.toml)의 기본 카메라 입력은 샘플 파일 경로입니다. 로컬 MP4를 그 경로에 준비하거나 `camera` 값을 준비한 파일 경로로 바꿉니다.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[replay]'
```

```bash
./run --frames 12 --fps 30 --snapshots board-frames > states.jsonl 2> frames.jsonl
```

- `frames.jsonl`의 `sequence`와 `frame_id`가 증가하는지 확인합니다. 번호의 간격은 출력 작업자가 건너뛴 캡처를 보여줍니다. `output_monotonic_ns` 간격으로 출력 주기를 봅니다.
- `states.jsonl`에서 `models`의 모델 버전과 입력 `frame_id`, `inference_issues`를 확인합니다. 기본 모드에서는 출력과 분석이 각 작업자의 최신 프레임으로 진행됩니다. `--sync`를 붙이면 한 프레임의 분석을 마친 뒤 그 프레임을 출력합니다.
- `board-frames`의 PPM을 PC로 가져와 픽셀을 확인합니다. 실물 카메라에서 타이밍을 측정할 때는 `--snapshots`를 생략해 파일 쓰기의 영향을 줄일 수 있습니다.
- `output/evidence/observations.jsonl`에서 `collect` 기록의 속도·IMU와 `infer` 기록의 관측값을 확인합니다. 모델 입력 프레임 ID, 신호등 검출 상자, 정지선·횡단보도 마스크의 픽셀 수를 함께 기록합니다. 로그는 실행마다 이어 쓰며 `run_id`로 실행을 구분합니다.

관측 로그 경로는 `config.toml`의 `[adapter_options.evidence].path`에 지정합니다. 기록에 실패하면 주행상태 JSON의 `recording_issue`에서 사유를 확인할 수 있습니다.

기본 실행에서 IMU는 비활성 상태입니다. 신호등·정지선·속도 역할은 어댑터 연결을 기다리는 상태입니다. 프레임 출력과 관측 로그는 이어지며, 판정에 필요한 관측이 부족하면 앱은 판단불가를 표시합니다.

기본 보드 설정은 호스트 단조 시계를 사용합니다. 같은 시계로 정렬한 실물 카메라 입력을 연결하면 `output_monotonic_ns - captured_at_ns`로 캡처부터 출력 어댑터까지의 시간을 계산할 수 있습니다. 실제 패널 표시 지연은 디스플레이를 연결해 따로 측정합니다.

## 녹화 파일을 카메라 입력으로 사용

`config.toml`의 `[adapters]`에서 카메라 값에 파일 경로를 지정합니다.

```toml
[adapters]
camera = "fixtures/video/sample01.mp4"
```

파일 어댑터가 설정 파일의 디렉터리를 기준으로 경로를 해석합니다. 파일이 끝나거나 `--frames`에 도달하면 실행을 종료합니다. RGB만 있는 영상은 깊이 픽셀을 측정 불가로 제공합니다.

```bash
./run --frames 60
```

## 카메라·센서·모델·영상 출력 패키지 등록

각 담당자는 맡은 어댑터의 팩터리를 Python 패키지에 등록합니다. 아래는 등록 키의 예시입니다. 각 패키지의 `pyproject.toml`에는 해당 패키지가 제공하는 키만 넣습니다.

```toml
[project.entry-points."dilemma_zone.adapters"]
"camera.board" = "board_camera:build"
"imu.board" = "board_imu:build"
"speed.board" = "board_speed:build"
"traffic.vision" = "traffic_model:build"
"stopline.vision" = "stopline_model:build"
"video_output.board" = "board_display:build"
```

팩터리 `build(context)`에는 [AdapterContext](../src/dilemma_zone/adapter_plugins.py)가 전달됩니다.

| 역할 | 반환 타입과 계약 |
| --- | --- |
| 카메라 | [`ReadCameraFramesPort`](../src/dilemma_zone/application/ports/camera/port.py)를 구현합니다. `CameraFrame`에 같은 촬영 묶음의 RGB·depth와 보정 ID를 담습니다. `context.session_id`와 `context.clock.now()`의 시계 기준을 사용해 수신·정렬 시각을 기록합니다. 장치의 새 프레임이 없을 때는 빈 튜플을 반환합니다. |
| IMU | [`ReadImuSamplesPort`](../src/dilemma_zone/application/ports/imu/port.py)를 구현합니다. 새 표본을 시각 순서로 반환하고, 센서 시각을 카메라의 공통 시계에 맞춥니다. `[application].imu_enabled = true`에서 연결합니다. |
| 속도 | [`ReadSpeedObservationPort`](../src/dilemma_zone/application/ports/speed/port.py)를 구현합니다. m/s 단위의 속력과 측정 시각을 담은 관측을 반환합니다. |
| 신호등(`traffic`)·정지선(`stopline`) | [`ModelInferencePort`](../src/dilemma_zone/application/ports/model_inference/port.py)를 구현합니다. 결과에 역할과 동일한 `context.model_id`, `model_input.sequence`, 프레임 ID와 촬영 시각(`aligned_at` 또는 `source_at`)을 반환합니다. |
| 원본 영상 출력(`video_output`) | [`VideoSink`](../src/dilemma_zone/application/ports/video_output/port.py)의 `write_frame(sequence, frame)`을 구현합니다. 현재 순번과 원본 `CameraFrame`을 받습니다. |

장치나 모델에 종료 호출이 필요하면 팩터리에서 `context.resources.callback(adapter.close)`로 등록합니다. 앱은 선택한 팩터리를 세션 시작 시 한 번 호출하고 세션 종료 후 등록된 자원을 닫습니다. 카메라 읽기와 모델 실행은 동기 호출이므로, 장치 단절이나 오류를 감지하면 각 어댑터가 반환하거나 예외를 올려야 합니다.

모델 어댑터와 로그·HUD는 [공통 모델 결과 타입](../src/dilemma_zone/application/ports/model_inference/dto.py)을 공유합니다.

- `TrafficResult.detections`에는 색·라벨, 점수, 원본 프레임 좌표의 `(x0, y0, x1, y1)` 상자를 담습니다.
- `StopLineResult.mask`에는 원본 크기의 행 우선 `uint8` 클래스 마스크를 담습니다. 클래스는 배경 `0`, 정지선 `1`, 횡단보도 `2`입니다.
- 판정에 사용할 확정 관측은 `observations`에 담습니다. 속도·거리·신호 주기 등을 아직 얻지 못한 경우 해당 관측은 비워 둡니다. 검출 후보와 분할 마스크는 로그와 HUD에서 활용할 수 있습니다.

영상 파일 경로는 `camera` 어댑터가 해석합니다. 녹화 영상에서 계산한 속도를 재생할 때는 원본 시각과 대응하는 속도 관측을 `ReadSpeedObservationPort`로 공급합니다.

## 보드 로컬 설정

각 어댑터를 `./run`과 같은 Python 환경에 설치합니다. `config.toml`의 `[adapters]`에서 역할별로 `모듈:팩터리` 경로를 지정합니다. 패키지가 등록한 ID도 사용할 수 있습니다.

```toml
[adapters]
camera = "board_camera:build"
imu = "board_imu:build"
speed = "board_speed:build"
traffic = "traffic_model:build"
stopline = "stopline_model:build"
video_output = "board_display:build"

[models]
traffic = "models/traffic/model/model.onnx"
stopline = "models/stopline/model/model.onnx"

[adapter_options.camera]
device = "/dev/video0"
```

조립부는 `[adapters]`와 `[models]`의 키를 맞춰 경로를 전달합니다. 예를 들어 `[adapters].stopline`의 팩터리는 `[models].stopline`을 `context.options["model_path"]`로 받습니다. 앱이 설정 파일 위치를 기준으로 상대 경로를 해석합니다. 별도 모델 파일이 필요한 역할의 경로만 지정할 수 있습니다. 장치 번호 같은 옵션의 이름은 각 팩터리가 정합니다.

시계 팩터리를 호출할 때 `context.clock.now()`는 `[clock]`에 지정한 초기 시각을 제공합니다. 이후 팩터리에는 선택한 시계 어댑터가 전달됩니다.

```bash
./run --frames 60 > states.jsonl 2> frames.jsonl
```

어댑터를 하나씩 활성화하고, 담당자가 입력 장치·모델 버전·프레임 로그와 보드 실행 결과를 PR에 기록합니다.

## 구현 확인 기준

1. 카메라·IMU·속도를 하나씩 연결합니다. 로그에서 세션 ID, 측정 시각과 공통 시계, 카메라 RGB·depth 정렬을 확인합니다. 속도 관측은 m/s로 제공하고 수신 상태와 누락 사유를 확인합니다.
2. `traffic`과 `stopline`을 하나씩 연결합니다. `./run --sync --frames 3`으로 출력 순번·프레임 ID와 두 모델의 입력이 일치하는지 확인합니다. 관측 로그에서 검출 상자와 마스크 픽셀 수를 확인합니다.
3. `video_output`을 연결해 기본 실행으로 확인합니다. 추론이 느린 동안 영상이 계속 출력되는지 확인합니다. 기본 실행은 최신 프레임을 사용해 순번이 건너뛸 수 있습니다. `--snapshots`는 기본 `FrameProbe`를 선택한 경우 사용합니다.
4. `PYTHONPATH=src python3 -B -m unittest discover -s tests`로 앱의 연결 계약을 검증합니다. 실제 장치와 TIDL 런타임을 사용한 결과는 설치한 보드 환경에서 기록합니다.

## MVVM 연결 지점

`VideoSink`는 최신 RGB를 영상 컴포넌트에 넘깁니다. `OutputPort`는 주행상태와 유효한 판정을 `HudViewModel`에 넘깁니다. 검출 상자와 마스크는 공통 모델 결과 타입으로 읽고 입력 프레임 ID와 시각을 확인합니다. 기본 실행에서 `write_frame()`은 출력 작업자에서 호출되므로, GUI 위젯에 그리는 작업은 GUI 스레드에 전달합니다.
