# PC에서 영상으로 판정 과정 확인하기

[처음으로](../../README.md) · [실행 설정](../../configs/desktop.toml) · [모델 구성](../../models/README.md)

Linux와 Python 3.12 환경에서 확인했다. 카메라, TI 보드, GPU 없이 저장소에 포함된 `sample01.mp4`를 재생한다. 보드에서 촬영한 [실차주행영상](https://youtube.com/shorts/rqoX3aaHqWs)과 다른 입력이다.

## 설치와 실행

```bash
git clone --branch main https://github.com/hwayou/jonghap-project-2.git
cd jonghap-project-2
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[replay,cpu-inference,hud]'
./run demo
```

`./run`만 입력하면 보드 서비스가 시작된다. PC에서는 **demo**를 붙인다. 첫 실행에는 모델을 메모리에 올리는 시간이 든다. 실행 스크립트는 `DILEMMA_PYTHON`, 저장소의 `.venv/bin/python`, `python3` 순으로 인터프리터를 선택한다.

## 화면에서 볼 것

- 왼쪽 영상에는 신호등 검출 상자와 노면 분할 결과가 표시된다. 오른쪽에서 대상 신호, 황색 경과 시간, 추정 속도, 정지선 거리와 도달 시간을 확인한다.
- FlexiNet은 0.5초 간격의 프레임 13장을 사용한다. 영상의 첫 약 6초 동안은 속도가 비어 있을 수 있다. 입력이 부족하면 판정을 보류한다.
- 기본 영상의 **약 8~10초** 구간을 살펴본다. CPU 동기 재생을 검증했을 때 245번째 프레임부터 `stop`, 282번째부터 `neither`가 콘솔에 기록됐다. HUD는 첫 정지 또는 통과 판정을 5초 동안 유지하므로 최신 콘솔 판정과 다를 수 있다. 실행 환경에 따라 추론 완료 시점은 달라질 수 있다.
- `D`는 상세 정보 열기와 닫기, `Esc`는 종료다. `HELD`는 이전 프레임의 검출 결과를 표시 중이라는 뜻이다.

## 실행 옵션

| 명령 | 용도 |
| --- | --- |
| `./run demo` | 프레임마다 신호등·정지선 추론을 기다린다. CPU 성능에 따라 원본보다 느리게 재생된다. |
| `./run demo --no-sync` | 영상 수집과 추론을 독립적으로 진행한다. 처리하지 못한 프레임이 생길 수 있다. |
| `./run demo --no-window --frames 3` | 화면이 없는 환경에서 모델 로드와 첫 3프레임 추론을 확인한다. |
| `./run demo --no-window` | HUD 없이 끝까지 처리하고 판정과 통계를 출력한다. |

마지막 JSON의 `event`가 `run_stats`, `status`가 `completed`인지 확인한다. 기본 영상 전체는 519프레임이다. `models`에서 모델별 처리 성공·실패·건너뜀을 확인하고 `speed_windows`에서 속도 입력 구간의 처리 횟수를 확인한다. 추론 성공은 계산이 끝났다는 뜻이며 정답과 일치했는지는 별도의 검증이 필요하다.

## 다른 영상 사용

```bash
cp configs/desktop.toml configs/desktop.local.toml
```

복사본에서 `[adapters]`의 `camera`를 `"../fixtures/video/sample02.mp4"`처럼 변경한 뒤 `./run demo --config configs/desktop.local.toml`로 실행한다. 설정 안의 경로는 TOML 파일이 있는 폴더를 기준으로 해석한다. `[logging]`의 `enabled`를 `true`로 바꾸면 `output/evidence/observations.jsonl`에 기록한다. 다른 카메라의 화각과 설치 높이를 사용하면 거리 추정값도 달라진다.

### 선행 입력 실험용 축소 영상

[선행 입력 실험](../evaluation/inference-optimization/input-lookahead.md)을 재현할 때만 FFmpeg로 1440×810, 15 FPS 영상을 만든다.

```bash
ffmpeg -i fixtures/video/sample01.mp4 -map 0:v:0 -an \
  -vf "select='not(mod(n,2))',setpts=N/(15*TB),scale=1440:810:flags=area" \
  -r 15 -c:v libx264 -preset veryfast -crf 18 -g 15 -pix_fmt yuv420p \
  fixtures/video/sample01_1440x810_15fps.mp4
```
