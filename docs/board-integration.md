# 보드 실행 및 어댑터 연결

## 디스플레이 없이 확인

Linux의 Python 3.12 이상에서 저장소 루트의 `./run`을 실행합니다. [config.toml](../config.toml)의 기본 어댑터는 샘플 영상을 읽고 신호등·정지선 ONNX를 CPU에서 추론합니다. 사용할 모델 파일과 샘플 파일을 설정에 적힌 경로에 준비합니다.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[replay,cpu-inference]'
```

```bash
./run --frames 12 --fps 30 --snapshots board-frames > states.jsonl 2> frames.jsonl
```

- `frames.jsonl`의 `sequence`와 `frame_id`가 증가하는지 확인합니다. 번호의 간격은 출력 작업자가 건너뛴 캡처를 보여줍니다. `output_monotonic_ns` 간격으로 출력 주기를 봅니다.
- `states.jsonl`에서 `models`의 모델 버전과 입력 `frame_id`, `inference_issues`를 확인합니다. 기본 모드에서는 출력과 분석이 각 작업자의 최신 프레임으로 진행됩니다. `--sync`를 붙이면 한 프레임의 분석을 마친 뒤 그 프레임을 출력합니다.
- `board-frames`의 PPM을 PC로 가져와 픽셀을 확인합니다. 실물 카메라에서 타이밍을 측정할 때는 `--snapshots`를 생략해 파일 쓰기의 영향을 줄일 수 있습니다.
- `output/evidence/observations.jsonl`에서 `collect`와 `estimate_speed` 기록의 `speed`에서 속력·측정 시각·출처를 확인합니다. 이전 형식의 `collect` 기록에서는 센서 속도가 `hardware.speed`에 있습니다. IMU는 `hardware.latest_imu`, 검출 관측은 `infer` 기록에 있습니다. 모델 입력 프레임 ID, 신호등 검출 상자, 정지선·횡단보도 마스크의 픽셀 수를 함께 기록합니다. 로그는 실행마다 이어 쓰며 `run_id`로 실행을 구분합니다.

관측 로그 경로는 `config.toml`의 `[adapter_options.evidence].path`에 지정합니다. 기록에 실패하면 주행상태 JSON의 `recording_issue`에서 사유를 확인할 수 있습니다.

기본 실행은 IMU를 끄고 FlexiNet으로 속도를 추정합니다. 영상 6초 구간이 모이면 가운데 시점의 속도가 출력됩니다. CPU 모델은 검출 상자와 분할 마스크를 반환합니다. 판정에 필요한 관측이 부족한 동안 앱은 판단불가를 표시합니다.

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

## 카메라·속도·모델 패키지 등록

각 담당자는 맡은 어댑터의 팩터리를 Python 패키지에 등록합니다. 아래는 등록 키의 예시입니다. 각 패키지의 `pyproject.toml`에는 해당 패키지가 제공하는 키만 넣습니다.

```toml
[project.entry-points."dilemma_zone.adapters"]
"camera.board" = "board_camera:build"
"speed.board" = "board_speed:build"
"traffic.vision" = "traffic_model:build"
"stopline.vision" = "stopline_model:build"
```

팩터리 `build(context)`에는 [AdapterContext](../src/dilemma_zone/adapter_plugins.py)가 전달됩니다.

| 역할 | 반환 타입과 계약 |
| --- | --- |
| 카메라 | [`ReadCameraFramesPort`](../src/dilemma_zone/application/ports/camera/port.py)를 구현합니다. `CameraFrame`에 같은 촬영 묶음의 RGB·depth와 보정 ID를 담습니다. `context.session_id`와 `context.clock.now()`의 시계 기준을 사용해 수신·정렬 시각을 기록합니다. 장치의 새 프레임이 없을 때는 빈 튜플을 반환합니다. |
| 속도 | [`ReadSpeedObservationPort`](../src/dilemma_zone/application/ports/speed/port.py)를 구현합니다. m/s 단위의 속력과 측정 시각을 담은 관측을 반환합니다. |
| 영상 속도(`speed`, 모델 경로 지정) | `EstimateSpeedPort`가 요구하는 촬영 간격과 기준 프레임 앞뒤의 표본 수를 `window`로 선언합니다. `estimate_speed(request)`는 가운데 프레임의 촬영 시각과 출처(replay/live)를 보존하고, 속력(m/s)과 추정기 ID를 반환합니다. |
| 신호등(`traffic`)·정지선(`stopline`) | [`ModelInferencePort`](../src/dilemma_zone/application/ports/model_inference/port.py)를 구현합니다. `ModelResult`에 역할과 동일한 `context.model_id`, `model_input.sequence`, 프레임 ID와 촬영 시각(`aligned_at` 또는 `source_at`)을 반환합니다. |

장치나 모델에 종료 호출이 필요하면 팩터리에서 `context.resources.callback(adapter.close)`로 등록합니다. 앱은 선택한 팩터리를 세션 시작 시 한 번 호출하고 세션 종료 후 등록된 자원을 닫습니다. 카메라 읽기와 모델 실행은 동기 호출이므로, 장치 단절이나 오류를 감지하면 각 어댑터가 반환하거나 예외를 올려야 합니다.

## 보드 로컬 설정

각 어댑터를 `./run`과 같은 Python 환경에 설치합니다. `config.toml`의 `[adapters]`에서 역할별로 `모듈:팩터리` 경로를 지정합니다. 패키지가 등록한 ID도 사용할 수 있습니다.

```toml
[adapters]
camera = "board_camera:build"
speed = "board_speed:build"
traffic = "traffic_model:build"
stopline = "stopline_model:build"

[models]
traffic = "models/traffic/model/traffic_v2_yolox_nano_lite_960x416.onnx"
stopline = "models/stopline/model/stopline71621_mnv2_deeplabv3lite_960x416.onnx"
speed = ""

[adapter_options.camera]
device = "/dev/video0"
```

`[adapters].speed`는 두 모드가 공유하는 팩터리 이름입니다. `[models].speed`가 빈 문자열이거나 생략되면 센서의 `read_speed()`를 사용합니다. 모델 경로를 지정하면 `context.model_id`는 `"speed"`가 되고 팩터리는 `estimate_speed(request)`를 구현한 어댑터를 반환해야 합니다. 기본 팩터리는 모델 경로에 따라 FlexiNet 또는 미연결 센서 어댑터를 생성합니다. 기본 모델은 영상 시각 기준 2 Hz로 13장을 사용하므로 마지막 프레임보다 3초 전에 촬영한 프레임의 속력을 반환합니다. 실시간 재생에서는 최신 인식 결과와 속도 기준 시각의 차이가 기본 허용치인 0.5초를 넘을 수 있습니다.

조립부는 `[adapters]`와 `[models]`의 키를 맞춰 경로를 전달합니다. 예를 들어 `[adapters].stopline`의 팩터리는 `[models].stopline`을 `context.options["model_path"]`로 받습니다. 앱이 설정 파일 위치를 기준으로 상대 경로를 해석합니다. 별도 모델 파일이 필요한 역할의 경로만 지정할 수 있습니다. 장치 번호 같은 옵션의 이름은 각 팩터리가 정합니다.

시계 팩터리를 호출할 때 `context.clock.now()`는 `[clock]`에 지정한 초기 시각을 제공합니다. 이후 팩터리에는 선택한 시계 어댑터가 전달됩니다.

```bash
./run --frames 60 > states.jsonl 2> frames.jsonl
```

어댑터를 하나씩 활성화하고, 담당자가 입력 장치·모델 버전·프레임 로그와 보드 실행 결과를 PR에 기록합니다.
