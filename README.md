# 딜레마존 판정 앱

전방 영상에서 신호등과 정지선을 검출하고 차량 속도를 추정해, 황색 신호에서 정지·통과 가능 여부를 HUD에 표시합니다.

## A. 데스크톱에서 실행하기

Linux와 Python 3.12 이상을 사용합니다.

1. **저장소를 클론합니다.**

   ```bash
   git clone --branch develop https://github.com/hwayou/jonghap-project-2.git
   cd jonghap-project-2
   ```

2. **가상환경을 만들고 활성화합니다.**

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

3. **영상 재생, CPU 추론, HUD 의존성을 설치합니다.**

   ```bash
   python -m pip install -e '.[replay,cpu-inference,hud]'
   ```

4. **비동기로 실행합니다.** 최초 체크아웃에서는 먼저 [샘플 생성 명령](#b-샘플-비디오-바꾸기)으로 기본 설정의 1440×810 영상을 만듭니다. 기본 설정인 `[view].mode = "window"`에서 HUD 창이 열립니다. 영상 수집과 추론이 독립적으로 진행됩니다.

   ```bash
   ./run
   ```

5. **가속기가 없는 환경에서 판정흐름을 관찰하고 싶을 땐 동기 모드를 사용합니다.** 추론이 끝날 때 까지 다음 프레임 출력을 멈추기 때문에 영상이 느릴 수 있습니다.

   ```bash
   ./run --sync
   ```

비동기 HUD는 새 프레임이 먼저 도착하면 신호등 상자와 도로 마스크를 모델별로 마지막 검출 위치에 유지합니다. 화면의 `HELD` 옆 시간은 표시 중인 영상과 검출에 사용한 영상의 촬영 시각 차이입니다. 새 결과에서 검출이 사라지면 해당 표시도 지워집니다.

HUD는 황색 구간의 첫 `STOP` 또는 `GO`를 `YELLOW RESULT`로 고정하고 이후 계산 결과는 `LATEST CHECK`에 표시합니다. 같은 접근로에서 신호 색이 바뀌거나 잠시 가려져도 고정 결과는 유지됩니다. 유효한 속도가 0 m/s이면 고정 표시를 해제합니다. 교차로 통과는 연속 두 검출 프레임에서 위치가 대응된 신호등을 기준으로 판단합니다. 추적하던 신호등이 모두 사라진 첫 프레임부터 1초가 지난 검출 프레임에서도 모두 보이지 않으면 HUD에 `INTERSECTION / PASSED`를 표시합니다. 그 사이 기존 신호등이 하나라도 다시 보이면 타이머를 취소합니다. 다른 신호등의 새 검출이나 HUD에 남아 있는 이전 상자는 재검출로 세지 않습니다. 녹화 파일에서는 영상 시각, 실카메라에서는 촬영 시각을 사용합니다.

직진 신호등의 색은 빨강·노랑·초록에 동일한 온라인 HMM을 적용해 추정합니다. 매 관측에서 촬영 시차만큼 이전 색의 확률을 균등 분포 쪽으로 감쇠시킨 뒤, 검출한 색과 점수로 세 확률을 갱신합니다. HUD의 대상 상자와 판정은 확정된 색을 사용하고, 상자의 퍼센트는 그 색의 HMM 사후확률입니다. JSONL에는 원시 검출 색·점수와 대상 상자의 인덱스도 남습니다.

`[signal_target]`의 기본값은 기억 시간 상수 `hmm_memory_s = 0.60`, 검출 점수 1에 가정하는 관측 정확도 `hmm_observation_accuracy = 0.90`, 색을 확정하는 사후확률 `hmm_switch_probability = 0.70`입니다. 관측 정확도는 필터의 초기 가정입니다. 황색 전환을 뒤늦게 확정해도 시작 기준은 같은 대상에서 처음 관측한 황색 시각입니다. 마지막 초록과 첫 황색 사이에 프레임이 빠졌으면 HUD는 경과 시간을 범위로 표시하고, 판정은 가능한 가장 이른 시작을 기준으로 남은 시간을 계산합니다. 추적기가 작은 박스를 다시 찾을 때는 겹침뿐 아니라 중심 거리와 크기도 확인합니다. 검출이 없을 때는 `signal_hold_s`(기본 0.4초) 동안만 마지막 실측을 원래 시각으로 제공합니다. 프레임이 계속 들어오면 `signal_reacquire_grace_s`(기본 0.4초) 동안 같은 박스를 다시 찾을 수 있도록 사건을 기억합니다. 이 추가 구간에서 재검출 전까지, 또는 후보가 모호한 회차에는 판단불가입니다. 재검출 기한이 지나거나 영상 소스·시간축이 바뀌면 사건을 초기화합니다.

## B. 샘플 비디오 바꾸기

재생할 MP4를 `fixtures/video/`에 넣고 `config.toml`에서 기존 `camera` 값을 바꾼 뒤 다시 실행합니다.

```toml
[adapters]
camera = "fixtures/video/sample02.mp4"
```

같은 화각의 16:9 영상을 축소해도 정지선 관심 영역, 표시 마스크와 거리 계산은 입력 해상도에 맞춰집니다. 거리 보정값은 모델의 기준 해상도(1920×1080) 단위로 둡니다. 15 FPS 샘플에서 각 프레임의 검출을 화면으로 확인하려면 `./run --sync --fps 15`를 실행합니다.

1440×810·15 FPS 샘플은 원본에서 다음과 같이 생성합니다. 생성한 파일을 `[adapters].camera`에 지정합니다.

```bash
ffmpeg -i fixtures/video/sample01.mp4 -map 0:v:0 -an \
  -vf "select='not(mod(n,2))',setpts=N/(15*TB),scale=1440:810:flags=area" \
  -r 15 -c:v libx264 -preset veryfast -crf 18 -g 15 -pix_fmt yuv420p \
  fixtures/video/sample01_1440x810_15fps.mp4
```

## C. 보드에서 실행하기

보드에도 코드와 모델, 샘플 영상을 복사하고 A의 2단계처럼 가상환경을 만듭니다. 화면 없이 CPU 추론을 시험할 때는 `python -m pip install -e '.[replay,cpu-inference]'`로 의존성을 설치합니다.

**화면 출력 선택.** 디스플레이 출력 없이 실행하려면 `config.toml`의 `[view]`를 아래처럼 바꿉니다.

```toml
[view]
mode = "none"
```

**CPU에서 TIDL 가속기로 전환하기.** 기본 설정은 세 모델을 CPU에서 실행합니다. 보드에서는 SDK와 호환되는 TI ONNX Runtime, NumPy, Pillow, OpenCV를 앱이 사용하는 Python 3.12 이상 환경에 준비합니다. SDK의 시스템 Python에 설치된 패키지를 쓰려면 새 가상환경을 `python3 -m venv --system-site-packages .venv`로 만들고, 아래 출력에 `TIDLExecutionProvider`가 있는지 확인합니다. [TI ONNX Runtime 실행 예제](https://github.com/TexasInstruments/edgeai-tidl-tools/blob/11_00_06_00/examples/osrt_python/ort/onnxrt_ep.py)

```bash
.venv/bin/python -c 'import onnxruntime as ort; print(ort.get_available_providers())'
```

`config.toml`의 기존 `[adapters]`에서 가속할 모델의 파일명을 `onnx.py`에서 `tidl.py`로 바꿉니다.

```toml
traffic = "src/dilemma_zone/adapters/outbound/model_inference/traffic/tidl.py"
stopline = "src/dilemma_zone/adapters/outbound/model_inference/stopline/tidl.py"
speed = "src/dilemma_zone/adapters/outbound/speed/tidl.py"
```

신호등·정지선은 CPU와 TIDL에서 같은 RGB 입력을 OpenCV `INTER_AREA`로 축소합니다. 신호등은 축소한 뒤 BGR로 변환하고, 정지선은 채널별 정규화 표(LUT)를 재사용 텐서에 직접 씁니다. 이 변경으로 학습 기준 PIL 양선형 축소와는 검출 상자·마스크가 달라질 수 있습니다. 모델 패키지의 학습 기준 함수는 오프라인 비교에 사용할 수 있습니다.

각 어댑터는 해당 모델 패키지의 `artifacts/`를 읽습니다. CPU로 돌아갈 때는 해당 어댑터를 `onnx.py`로 바꿉니다.

**실행 통계 확인.**

```bash
./run --stats
```

실행이 끝나면 터미널 마지막 줄에 `run_stats`가 표시됩니다. 여기서 프레임 누락, 모델별 추론 결과, 앱의 평균 CPU 사용률을 확인합니다.

| 항목 | 내용 |
| --- | --- |
| 프레임 | 파일 전체를 재생했다면 `source_file_frames`(영상 메타데이터)와 `captured_frames`(수집)을 비교합니다. `probe_skipped_frames`는 수집 후 프레임 로그에서 건너뛴 수입니다. |
| 추론 | `models`에서 신호등·정지선별 성공(`succeeded`), 호출 후 실패(`failed`), 수집 후 미처리(`skipped`)를 확인합니다. |
| CPU | `process_cpu_percent`는 앱 실행 구간의 프로세스 평균입니다. 코어 하나를 계속 사용하면 100%입니다. |

**가속기 로그 확인.** TIDL은 지원하는 연산을 가속기에 배정하고 나머지는 CPU에서 실행할 수 있습니다. TDA4VM SK(Edge AI Starter Kit SDK)에서는 아래 두 터미널을 열어 실제 추론 중 `C7x_1`의 레이어 실행 사이클을 확인합니다. [TI 가속기 로그 안내](https://software-dl.ti.com/codegen/docs/tvm/tvm_tidl_users_guide/infering.html#debugging-inference)

```bash
# 터미널 1 · C7x 로그 열기
/opt/vx_app_arm_remote_log.out

# 터미널 2 · 저장소 루트에서 TIDL 추론 로그를 켜고 실행
TIDL_RT_DEBUG=1 ./run
```

**보드 사용률 확인.** TI의 `perf_stats`를 Release로 빌드한 보드에서는 별도 SSH 터미널에서 A72·C7x 부하와 지원되는 하드웨어 가속기별 사용률을 확인할 수 있습니다. [TI 빌드 및 출력 예시](https://github.com/TexasInstruments/edgeai-gst-apps/blob/main/scripts/perf_stats/README.md)

```bash
/opt/edgeai-gst-apps/scripts/perf_stats/bin/Release/perf_stats
```

## D. RealSense USB 카메라와 HDMI 모니터로 실행하기

TDA4VM 보드의 [config.board.toml](config.board.toml)은 D435i의 컬러 입력과 HDMI 전체 화면 HUD를 선택합니다. SDK의 OpenCV, ONNX Runtime, PyGObject, GStreamer `appsrc`와 `kmssink`를 사용합니다. 시스템 패키지를 사용할 수 있는 가상환경에서 RealSense 바인딩을 설치합니다.

```bash
.venv/bin/python -m pip install pyrealsense2==2.59.2.11152
```

보드의 프로젝트 디렉터리에서 아래 명령으로 실행합니다. SSH 연결을 닫은 뒤에도 서비스가 계속 실행됩니다. 이 보드에서 연속 실행할 때 사용한 설정은 모델당 CPU 추론 스레드 1개, CPU 0번 코어의 75%입니다. 모델 워커의 nice 값은 10으로 설정해 카메라와 HUD가 먼저 실행됩니다.

```bash
systemd-run --unit=dilemma-live --collect --working-directory="$PWD" \
  -p AllowedCPUs=0 -p CPUQuota=75% -p CPUQuotaPeriodSec=20ms \
  --setenv=OPENCV_FOR_THREADS_NUM=1 --setenv=OPENBLAS_NUM_THREADS=1 \
  --setenv=OMP_NUM_THREADS=1 "$PWD/run" --config "$PWD/config.board.toml"
journalctl -fu dilemma-live
```

종료는 `systemctl stop dilemma-live`로 합니다. D435i는 1920×1080·15fps로 촬영하고 카메라 어댑터가 앱 입력을 1440×810으로 축소합니다. 추론과 화면 출력이 밀리면 중간 프레임을 건너뜁니다. `[view].display_index`는 연결된 HDMI 모니터 중 0부터 시작하는 번호입니다.

보드 설정은 RGB만 수집합니다. RGB-D가 필요하면 `[adapter_options.camera].depth_enabled = true`로 설정합니다. 어댑터가 동기화된 깊이를 장치의 공장 보정값으로 컬러 좌표에 정렬하고, 실제 깊이 단위와 함께 앱에 전달합니다.

속도 입력은 `speed/visual_imu.py`이고, `[adapter_options.speed].visual_adapter`가 영상 모델을 선택합니다. 칼만 필터의 상태는 전방 속도와 가속도입니다. 지연된 영상 결과가 도착하면 가운데 프레임 시각에서 속도를 보정하고, 최신 프레임까지 다시 예측합니다. 실카메라에서는 같은 D435i의 보정된 전방 가속도 표본도 해당 관측 시각에 반영합니다. 이 가속도 스트림은 신호등·정지선 입력 버퍼의 `imu_enabled`와 독립적입니다.

Arago 2025.01의 TDA4VM에서는 D435i 내장 IMU에 커널 HID 센서 허브와 IIO 가속도·자이로 드라이버가 필요합니다. 이 보드의 `6.12.17-ti-00773-gcdcaeac783e3-dirty`용 모듈은 `/lib/modules/$(uname -r)/updates/realsense-imu/`에 설치했습니다. 연결 후 `cat /sys/bus/iio/devices/iio:device*/name`에서 `accel_3d`와 `gyro_3d`, RealSense SDK에서 `Motion Module`을 확인할 수 있습니다. 커널을 교체하면 새 버전에 맞는 모듈이 필요합니다.

카메라가 차량 정면을 향하면 기본 전진축은 `forward_axis = "z"`입니다. 앱을 시작할 때 차량을 정지시켜 약 1초 동안 안정된 표본으로 전진축의 중력 성분과 영점 편향을 측정할 수 있게 합니다. 장착 방향이 다르면 `x`, `y`, `z` 및 음의 축 중 전진 방향을 지정합니다. 정지 시 측정한 해당 축의 평균값(m/s²)을 알고 있으면 `rest_accel_mps2`로 지정할 수 있습니다. 고정 장착·전진 주행을 가정하며 주행 중 경사가 변하면 속도에 오차가 생길 수 있습니다.

첫 영상 속도 보정 후 활성 캡처 중 앱 시계로 매 1초가 되는 첫 프레임에서 예측을 게시합니다. 새 영상 결과가 들어오면 즉시 보정하고 다음 1초 주기를 시작합니다. 영상 파일의 운동 계산은 촬영 시간축을 따릅니다. IMU가 없거나 보정·연속성 조건을 충족하지 못하면 영상 속도로 추정한 가속도를 사용합니다. 첫 관측만 있을 때 평균 가속도는 0이므로 다음 보정까지 예측 속도가 같을 수 있습니다.

HUD는 `SPEED KF`(필터 단독) 또는 `SPEED KF+IMU`(가속도 융합)로 표시합니다. 콘솔의 `speed_filter`에는 이번 예측의 시각·분산과 마지막 영상 관측 ID·촬영 시각이 기록됩니다. `max_anchor_age_s`(기본 10초)를 넘긴 예측은 STALE로 처리해 판정에서 제외합니다. 필터의 초기 잡음 설정은 영상 속도 표준편차 1 m/s, 가속도 관측 표준편차 0.5 m/s², jerk 잡음 스펙트럼 밀도 1 m²/s⁵입니다. 각각 `speed_std_mps`, `accel_std_mps2`, `jerk_density`로 조정할 수 있으며 실차 오차는 별도로 검증해야 합니다.

### 샘플에서 세 모델을 비동기로 실행하기

보드에 `fixtures/video/sample01_1440x810_15fps.mp4`를 준비하고 프로젝트 디렉터리에서 실행합니다.

```bash
./run --config config.sample01.board.toml --fps 15 --stats
```

[샘플 보드 설정](config.sample01.board.toml)은 신호등, 정지선, FlexiNet 속도 추정을 TIDL로 실행합니다. 영상 수집과 추론은 독립적으로 진행하고, 속도는 0.5초 간격의 13장 중 가운데 프레임을 기준으로 계산합니다. 보드가 처리하는 동안 들어온 구간 중 최신 구간을 다음 추론에 사용합니다. 녹화 샘플에서 같은 황색 사건의 입력 복구 기한은 영상 시각으로 계산하고, 실시간 입력은 앱 시계를 사용합니다. 종료 시 `speed_windows`에서 준비된 구간과 실제 처리한 구간 수를 확인할 수 있습니다.

속도 어댑터는 원본 3D 합성곱의 시간 이웃을 채널로 묶어 2D 합성곱 그래프를 반복 호출합니다. 기존 학습 가중치를 사용하며 마지막 게이트와 속도 회귀는 CPU에서 계산합니다. 모델 파일, 회귀 가중치, 컴파일 산출물은 [속도 모델 패키지](models/speed/temporal)에 있습니다. TI 컴파일 환경에서 재생성하려면 다음 명령을 사용합니다.

```bash
python3 models/speed/temporal/build.py models/speed/model/nuimages-l1-j721e.onnx \
  /tmp/flexinet-temporal-build fixtures/video/sample0[1-8].mp4
```

## E. 주요 파일 위치

| 위치 | 용도 |
| --- | --- |
| `models/{traffic,stopline,speed}/model/` | 신호등·정지선·속도 ONNX 모델 위치 |
| [adapters/outbound/](src/dilemma_zone/adapters/outbound/) | 카메라, 속도 센서, 모델 등의 어댑터 위치 |
| [config.toml](config.toml) | 실행 설정 |

TDA4VM 최적화 전후 수치와 발표용 CSV는 [이슈 #88 실험 자료](docs/evaluation/issue-88/README.md)에 정리했습니다.
