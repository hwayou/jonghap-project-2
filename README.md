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
   ./run --config config.desktop.toml
   ```

5. **가속기가 없는 환경에서 판정흐름을 관찰하고 싶을 땐 동기 모드를 사용합니다.** 추론이 끝날 때 까지 다음 프레임 출력을 멈추기 때문에 영상이 느릴 수 있습니다.

   ```bash
   ./run --config config.desktop.toml --sync
   ```

비동기 HUD는 새 프레임이 먼저 도착하면 신호등 상자와 도로 마스크를 모델별로 마지막 검출 위치에 유지합니다. 화면의 `HELD` 옆 시간은 표시 중인 영상과 검출에 사용한 영상의 촬영 시각 차이입니다. 새 결과에서 검출이 사라지면 해당 표시도 지워집니다.

HUD의 판정은 `STANDBY`로 시작합니다. 통과가 가능하면 `GO`, 정지만 가능하면 `STOP`을 표시하고 그 결과와 근거를 5초 동안 유지합니다. 정지와 통과가 모두 불가능한 최신 판정은 `NEITHER`로 표시하며 이후 판정이 갱신될 수 있습니다. 5초간 표시한 `GO`·`STOP`은 같은 황색 사건에서 다시 고정하지 않습니다. 교차로 통과는 연속 두 검출 프레임에서 위치가 대응된 신호등을 기준으로 판단합니다. 추적하던 신호등이 모두 사라진 첫 프레임부터 1초가 지난 검출 프레임에서도 모두 보이지 않으면 HUD의 판정 근거 영역에 `Intersection passed`를 표시합니다. 그 사이 기존 신호등이 하나라도 다시 보이면 타이머를 취소합니다. 다른 신호등의 새 검출이나 HUD에 남아 있는 이전 상자는 재검출로 세지 않습니다. 녹화 파일에서는 영상 시각, 실카메라에서는 촬영 시각을 사용합니다.

HUD와 판정은 선택된 직진 신호등의 검출 색을 즉시 반영합니다. HUD의 퍼센트는 모델의 검출 점수입니다. 첫 황색 검출의 촬영 시각으로 황색 사건을 시작하고, 같은 신호등에서 3초 이내에 적색·녹색을 거쳐 다시 황색이 검출되면 처음 저장한 시작 시각과 사건 ID를 사용합니다. 황색이 연속으로 검출되면 같은 시작 시각을 사용해 남은 시간이 다시 늘어나지 않습니다. JSONL에는 검출 색·점수와 대상 상자의 인덱스가 남습니다.

마지막 녹색과 첫 황색 사이에 프레임이 빠졌으면 HUD는 경과 시간을 범위로 표시하고, 판정은 가능한 가장 이른 시작을 기준으로 남은 시간을 계산합니다. 추적기가 작은 박스를 다시 찾을 때는 겹침뿐 아니라 중심 거리와 크기도 확인합니다. 검출이 없을 때는 `signal_hold_s`(기본 0.4초) 동안 마지막 관측을 원래 시각으로 제공합니다. 프레임이 계속 들어오면 `signal_reacquire_grace_s`(기본 0.4초) 동안 같은 박스를 다시 찾을 수 있습니다. 이 추가 구간에서 재검출 전까지, 또는 후보가 모호한 회차에는 판단불가입니다. 재검출 기한이 지나거나 영상 소스·시간축이 바뀌면 사건을 초기화합니다.

## B. 샘플 비디오 바꾸기

재생할 MP4를 `fixtures/video/`에 넣고 사용하는 설정 파일의 `[adapters].camera`를 변경합니다. 데스크톱 예시는 `config.desktop.toml`입니다.

```toml
[adapters]
camera = "fixtures/video/sample02.mp4"
```

같은 화각의 16:9 영상을 축소해도 정지선 관심 영역, 표시 마스크와 거리 계산은 입력 해상도에 맞춰집니다. 거리 보정값은 모델의 기준 해상도(1920×1080) 단위로 둡니다. 15 FPS 샘플에서 각 프레임의 검출을 화면으로 확인하려면 `./run --config config.desktop.toml --sync --fps 15`를 실행합니다.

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

**CPU에서 TIDL 가속기로 전환하기.** 데스크톱 기본 설정은 신호등·정지선 모델을 CPU에서 실행합니다. MP4 입력의 속력은 동기화된 IMU 표본이 없어 미확정으로 표시합니다. 보드에서는 SDK와 호환되는 TI ONNX Runtime, NumPy, Pillow, OpenCV를 앱이 사용하는 Python 3.12 이상 환경에 준비합니다. SDK의 시스템 Python에 설치된 패키지를 쓰려면 새 가상환경을 `python3 -m venv --system-site-packages .venv`로 만들고, 아래 출력에 `TIDLExecutionProvider`가 있는지 확인합니다. [TI ONNX Runtime 실행 예제](https://github.com/TexasInstruments/edgeai-tidl-tools/blob/11_00_06_00/examples/osrt_python/ort/onnxrt_ep.py)

```bash
.venv/bin/python -c 'import onnxruntime as ort; print(ort.get_available_providers())'
```

`config.toml`의 기존 `[adapters]`에서 가속할 모델의 파일명을 `onnx.py`에서 `tidl.py`로 바꿉니다.

```toml
traffic = "src/dilemma_zone/adapters/outbound/model_inference/traffic/tidl.py"
stopline = "src/dilemma_zone/adapters/outbound/model_inference/stopline/tidl.py"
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

TDA4VM 보드의 기본 [config.toml](config.toml)은 D435i의 컬러 입력과 HDMI 전체 화면 HUD를 선택합니다. SDK의 OpenCV, ONNX Runtime, PyGObject, GStreamer `appsrc`와 `kmssink`를 사용합니다. 시스템 패키지를 사용할 수 있는 가상환경에서 RealSense 바인딩을 설치합니다.

```bash
.venv/bin/python -m pip install pyrealsense2==2.59.2.11152
.venv/bin/python -m pip install --no-build-isolation -e .
```

보드에서 C 컴파일러와 Python 개발 헤더를 준비한 뒤 위 명령으로 설치하면 카메라·HUD 축소와 정지선 마스크에 쓰는 NEON 확장을 빌드합니다. `PYTHONPATH=src .venv/bin/python -c 'from dilemma_zone import _neon; print(_neon.__file__)'`으로 로드 경로를 확인할 수 있습니다. 실카메라 설정은 신호등·정지선 두 모델을 TIDL로 실행하고, 속력은 D435i 가속도계에서 추정합니다.

보드의 `config.toml`에는 기본 카메라(RealSense), 조회 주기(15 Hz), HDMI HUD, IMU 전진축, CPU 상한(한 코어의 75%)과 주행 기록 설정이 있습니다. 변경한 값은 다음 실행부터 적용됩니다. `[run].background = true`이면 SSH를 닫아도 계속 실행되며, `false`이면 터미널에서 실행하고 Ctrl+C로 종료합니다.

D435i는 1920×1080·15fps로 촬영하고 카메라 어댑터가 앱 입력을 1440×810으로 축소합니다. 추론과 화면 출력이 밀리면 중간 프레임을 건너뜁니다. `[view].display_index`는 연결된 HDMI 모니터 중 0부터 시작하는 번호입니다.

보드 설정은 RGB만 수집합니다. RGB-D가 필요하면 `[adapter_options.camera].depth_enabled = true`로 설정합니다. 어댑터가 동기화된 깊이를 장치의 공장 보정값으로 컬러 좌표에 정렬하고, 실제 깊이 단위와 함께 앱에 전달합니다.

`[live_approach]`를 지정하면 실카메라에도 영상 재생과 같은 평면 도로 계산을 적용합니다. 정지선 마스크에서 차로 안의 픽셀을 골라 거리를 추정하고, IMU 속력과 시각이 맞으면 도달 시간을 계산합니다. 기본 실차 설정은 샘플에서 가져온 투영값과 황색 3초를 사용합니다. 거리 보정값은 카메라를 고정한 상태에서 확인하고, 황색 시간은 시험할 신호에 맞춰 조정합니다. 로그의 `flat-road-estimate`와 `configured-yellow-duration`은 이 설정을 사용한 관측입니다.

카메라를 거꾸로 고정했을 때는 `[adapter_options.camera].rotate_180 = true`를 사용합니다. RGB와 깊이를 함께 돌린 뒤 추론과 화면에 전달합니다. 정방향으로 장착할 때는 `false`로 설정합니다.

실카메라에서는 `./run`을 차량 **정차 상태에서 시작**합니다. `speed/imu_only.py`가 D435i 가속도계를 열고 안정된 첫 1초의 전방 측정값으로 장착 자세에 따른 중력 성분과 영점 편향을 추정합니다. 이때 초기 속력을 0으로 둡니다. 보정 중에는 속력을 미확정으로 표시합니다. 속도 어댑터가 가속도 표본을 읽고, 수집 서비스에는 속도 관측을 전달합니다.

Arago 2025.01의 TDA4VM에서는 D435i 내장 IMU에 커널 HID 센서 허브와 IIO 가속도·자이로 드라이버가 필요합니다. 이 보드의 `6.12.17-ti-00773-gcdcaeac783e3-dirty`용 모듈은 `/lib/modules/$(uname -r)/updates/realsense-imu/`에 설치했습니다. 연결 후 `cat /sys/bus/iio/devices/iio:device*/name`에서 `accel_3d`와 `gyro_3d`, RealSense SDK에서 `Motion Module`을 확인할 수 있습니다. 커널을 교체하면 새 버전에 맞는 모듈이 필요합니다.

고정 장착 방향에 맞춰 `[adapter_options.speed].forward_axis`를 지정합니다. 기본값은 `z`이고 `x`, `y`, `-x`, `-y`, `-z`도 사용할 수 있습니다. 저역통과 필터(기본 시정수 0.15초)로 진동을 줄인 뒤 실제 표본 간격으로 전방 가속도를 사다리꼴 적분합니다. HUD의 `SPEED IMU`는 적분한 속도의 크기입니다.

시작 영점은 `initial_calibration_s`(1초) 동안 정차해서 잡습니다. 이후 필터를 거친 전방 가속도의 최대·최소 차이가 `2 × quiet_accel_mps2`(0.30m/s²) 이내인 구간이 `stationary_hold_s`(5초) 이어지면 속력을 0으로 보정하고, 그 구간의 원시 전방 가속도 평균으로 영점을 다시 잡습니다. 같은 구간에서는 한 번 보정합니다. 등속이나 일정한 가속 상태에서도 조건을 만족할 수 있으므로 실제 정차 시각은 동승자 표식이나 외부 속도와 대조합니다. 보정 후 IMU 표본 공백이 0.25초를 넘거나 측정 시간축이 바뀌면 속력을 미확정으로 표시합니다. 이 경우 차량을 정차시킨 뒤 앱을 다시 시작해 초기 속도를 설정합니다.

### 속도 공급원 선택

앱은 `[adapters].speed`에 선택한 어댑터의 `read_speed()`에서 속력(m/s), 측정 시각과 품질을 읽습니다. 속력 0은 정차이며, 무효 표본은 속력을 비우고 사유를 기록합니다.

| `[adapters].speed` | 입력 및 설정 |
| --- | --- |
| `"imu_only"` | 현재 보드 기본값. D435i의 전방 가속도를 적분합니다. |
| `"gps"` | `[adapter_options.speed]`에 `device = "/dev/ttyUSB0"`처럼 실제 직렬 장치와 `baud_rate = 9600`처럼 수신기 데이터율을 지정합니다. NMEA RMC의 유효한 지상 속력과 UTC 측정 시각을 사용하므로 보드 시계를 UTC와 동기화합니다. |
| `"flexinet"` | CPU에서 기본 모델을 사용합니다. 보드에서 컴파일한 시간 모델을 쓰려면 `[adapter_options.speed]`에 `backend = "tidl"`을 지정합니다. 다른 가중치 경로는 `[models].speed`로 지정합니다. |

FlexiNet 어댑터는 이미 수집된 프레임을 받아 최신 13장 구간을 독립 워커에서 처리합니다. 속도 조회는 추론을 기다리지 않으며, 완성된 값에는 가운데 프레임의 시각이 붙습니다. GPS와 IMU 선택 시 영상 속도 세션을 열지 않습니다.

### 실차 주행 기록하기

보드의 프로젝트 디렉터리에서 차량을 정차시킨 상태로 시작합니다.

```bash
cd /root/dilemma-zone
./run
```

주행 파일 저장은 `config.toml`의 `[logging].enabled`에서 켜거나 끕니다. `true`이면 `[logging].path`에 저장하고, `false`이면 같은 카메라·IMU·HUD로 실행하면서 주행 파일과 마커를 생성하지 않습니다. `road_test = true`는 실카메라 실행을 실차 시험으로 지정하며, 파일 입력은 자동으로 재생 기록이 됩니다. `full_imu = false`이면 첫 실차 주행에는 전체 표본을, 이후에는 사건 구간을 저장합니다. `true`이면 매번 전체 표본을 저장합니다.

`READY`와 기록 폴더가 표시되면 실카메라 프레임, IMU 정차 보정, 두 모델의 결과, 디스크 체크포인트까지 확인된 상태입니다. 앱은 별도 서비스로 실행되어 SSH를 닫아도 기록을 계속합니다. 동승자는 보드에 연결한 터미널에서 `./run passenger`를 열고 실제 출발에 **d**, 바퀴가 완전히 멈춘 순간에 **s**, 황색 전환에 **y**를 누릅니다. **q**는 표시 도구만 종료합니다. 계기판 수치를 읽었다면 `./run mark speed 32 --source speedometer`처럼 km/h로 입력합니다. OBD·GNSS가 별도로 제공하는 측정값도 출처를 지정해 표시할 수 있습니다. 수동 표식의 시각은 관찰자가 키를 누른 보드 시각입니다.

```bash
./run status
./run stop
./run report output/drives/<주행폴더>
```

주행마다 영구 저장소 `output/drives/`에 폴더 하나가 생깁니다. 시작·종료 UTC, 부팅 ID, 단조 시계 기준점, 실제 센서 식별자, 코드·모델 해시 및 체크포인트는 `run.json`, 설정 원본은 `config.toml`에 있습니다. `summary.csv`는 약 1초 단위의 수집·추론·누락 수, 가속도 통계, 속력과 품질을 담습니다. `events.jsonl`은 보정·출발·정차·표본 공백·황색·판정 변화와 그 근거를, `detail.jsonl`은 사건 전후 각 5초의 프레임 식별자, 신호 후보·점수·선택 색과 정지선 위치를 담습니다. 겹치는 구간은 한 번만 기록하고 시작·종료 부근은 실제로 수집된 범위만 저장합니다. `reference.csv`는 관찰자가 직접 남긴 표식·비교 속도입니다.

`imu.csv`에는 센서 측정 시각, 보드 환산·수신 시각, 원시 3축 가속도(m/s²), 보정 편향, 필터 출력, 정차 보정 직전의 부호 있는 적분 속도와 최종 속력(m/s)이 있습니다. 첫 실차 주행은 전체 표본을 저장합니다. 이동 추정 또는 관찰자 출발 표시가 있고 전체 IMU를 저장한 실차 기록이 정상 종료되면 이후 주행은 사건 구간만 저장합니다. `./run start --check`로 하는 정차 점검은 별도 분류이며 첫 실차 주행 순서에 포함되지 않습니다. 점검은 `./run stop --check`로 종료합니다. 샘플 재생은 `replay`로 기록하고 IMU·차량 속력 칸은 비워 둡니다.

종료 후 PC에서 `scp -r root@192.168.0.100:/root/dilemma-zone/output/drives/<주행폴더> .`로 폴더 전체를 복사합니다. 강제 종료된 실행도 마지막 체크포인트의 파일 길이까지만 읽어 집계합니다. 실제 차량 이동 자료에는 외부 관찰의 출발·정차 시각을 함께 제시하고, 속도 정확도를 제시할 때는 같은 시각의 독립 기준 속도와 비교합니다.

### 보드에서 녹화 샘플 재생하기

보드에 `fixtures/video/sample01_1440x810_15fps.mp4`를 준비하고 프로젝트 디렉터리에서 실행합니다.

```bash
./run --config config.sample01.board.toml --fps 15 --stats
```

[샘플 보드 설정](config.sample01.board.toml)은 신호등·정지선과 FlexiNet 영상 속도를 추론합니다. FlexiNet은 TIDL에서 실행하며, 영상 속도는 첫 입력 구간이 준비된 뒤 표시됩니다. 정지·통과 가능 여부 두 값은 주행 로그에 기록합니다. 도메인 판정은 통과 가능일 때 `go`, 정지만 가능할 때 `stop`, 둘 다 불가능할 때 `neither`입니다.

별도로 선택할 수 있는 영상 속도 어댑터는 원본 3D 합성곱의 시간 이웃을 채널로 묶어 2D 합성곱 그래프를 반복 호출합니다. 기존 학습 가중치를 사용하며 마지막 게이트와 속도 회귀는 CPU에서 계산합니다. 모델 파일, 회귀 가중치, 컴파일 산출물은 [속도 모델 패키지](models/speed/temporal)에 있습니다. TI 컴파일 환경에서 재생성하려면 다음 명령을 사용합니다.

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
