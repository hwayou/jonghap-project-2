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

4. **비동기로 실행합니다.** 기본 설정인 `[view].mode = "window"`에서 HUD 창이 열립니다. 영상 수집과 추론이 독립적으로 진행됩니다.

   ```bash
   ./run
   ```

5. **가속기가 없는 환경에서 판정흐름을 관찰하고 싶을 땐 동기 모드를 사용합니다.** 추론이 끝날 때 까지 다음 프레임 출력을 멈추기 때문에 영상이 느릴 수 있습니다.

   ```bash
   ./run --sync
   ```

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

## D. 영상에서 실물 카메라로 입력 교체하기

아래 경로의 카메라 어댑터 스켈레톤 코드를 구현한 뒤, `config.toml`의 `[adapters]`에서 어댑터를 교체합니다.
 [카메라 스켈레톤](src/dilemma_zone/adapters/outbound/camera/_board.py)

```toml
[adapters]
camera = "src/dilemma_zone/adapters/outbound/camera/_board.py"
```

## E. 주요 파일 위치

| 위치 | 용도 |
| --- | --- |
| `models/{traffic,stopline,speed}/model/` | 신호등·정지선·속도 ONNX 모델 위치 |
| [adapters/outbound/](src/dilemma_zone/adapters/outbound/) | 카메라, 속도 센서, 모델 등의 어댑터 위치 |
| [config.toml](config.toml) | 실행 설정 |

TDA4VM 최적화 전후 수치와 발표용 CSV는 [이슈 #88 실험 자료](docs/evaluation/issue-88/README.md)에 정리했습니다.
