# 딜레마존 판정 시스템

**[실차주행영상](https://youtube.com/shorts/rqoX3aaHqWs)** · [PC에서 실행](#pc에서-실행) · [시스템 설계](docs/architecture/overview.md) · [보드 성능](docs/evaluation/inference-optimization/README.md) · [실차 기록](docs/evaluation/road-tests/README.md)

교차로에 접근할 때 신호가 황색으로 바뀌면 **정지선 앞에 멈출 수 있을까? 현재 속도로 황색이 끝나기 전에 정지선에 도달할 수 있을까?** 두 조건을 모두 만족하기 어려운 구간을 딜레마존이라고 한다.

이 프로젝트는 전방 영상에서 직진 신호와 정지선을 찾고, 차량 속도와 남은 황색 시간을 추정해 두 조건을 각각 계산한다. TI TDA4VM SK 보드에서 실행하며, PC에서도 녹화 영상으로 판정 과정을 확인할 수 있다.

![샘플 영상에서 황색 신호를 검출하고 STOP을 표시한 실제 데스크톱 HUD](docs/images/hud-preview.png)

*PC에서 샘플 영상을 재생한 화면. 오른쪽 위의 STOP은 정지 조건만 충족했다는 뜻이다. 아래에는 추정 속도와 정지선까지의 거리, 도달 시간이 표시된다.*

> 연구용 시제품이다. 실차 기록에는 독립적으로 측정한 기준 속도와 판정 정답이 없어 실제 운전 판단에 사용할 수 없다.

## 판정 과정

![영상과 센서 입력부터 신호등·정지선 인식, 속도 추정, 판정과 출력까지](docs/images/architecture.svg)

신호등 검출 모델이 직진 신호를 추적하고, 노면 분할 모델이 찾은 정지선 위치로 거리를 추정한다. 앱은 속도와 거리를 관측한 시각을 확인한 뒤 반응 거리와 제동 거리, 정지선 도달 시간을 계산한다.

| 판정 | 정지 가능 | 황색 종료 전 정지선 도달 가능 |
| --- | :---: | :---: |
| **GO** | 가능 또는 불가능 | 가능 |
| **STOP** | 가능 | 불가능 |
| **NEITHER** | 불가능 | 불가능 |

판정에 필요한 관측이 없거나 유효 시간이 지나면 판단을 보류한다. 통과 조건은 정지선에 도달하는 시각을 기준으로 계산한다. [계산식과 예시](docs/architecture/overview.md#정지와-통과의-계산)에서 확인할 수 있다.

## 실험 결과

### TDA4VM 추론 최적화

TI SK-TDA4VM에서 같은 519프레임 영상을 재생하고 신호등과 정지선 모델을 TIDL로 병렬 실행했다. 두 모델이 사용할 영상의 전처리와 마스크 복원을 최적화하고 동시 처리 배치 수와 스레드 수를 조정했다.

| 지표 | 최적화 전 · 4회 | 최적화 후 · 1회 |
| --- | ---: | ---: |
| 평균 배치 처리 시간 | 592.50 ms | **81.02 ms** |
| 프레임 수신부터 결과 반영까지의 지연 P95 | 697.6 ms | **143.3 ms** |
| 모델별 처리량 | 3.25 FPS | **10.53 FPS** |

속도 모델, IMU, 화면 출력을 끈 상태에서 측정했다. [측정 조건과 원자료](docs/evaluation/inference-optimization/README.md)에 반복 횟수, 집계 방법과 단계별 결과를 정리했다.

### 실차 주행 기록

2026년 12월 8~9일 TDA4VM SK와 RealSense D435i에서 수집한 16회 주행을 집계했다.

| 누적 기록 시간 | 카메라 프레임 | 모델별 결과 | 황색 로그 | 추론 오류 |
| ---: | ---: | ---: | ---: | ---: |
| 3시간 7분 6초 | 93,283 | 92,655 | 35건 | 0건 |

여러 개발 버전의 마지막 디스크 체크포인트까지 합산했다. 황색 로그는 같은 신호에서 여러 번 기록될 수 있다. IMU 적분 속도에 200 km/h를 넘는 이상값이 있어 속도와 판정 정확도는 추가 검증이 필요하다. [주행별 통계와 한계](docs/evaluation/road-tests/README.md) · [판정 변화 기록](docs/evaluation/road-tests/yellow-and-decision-events.csv)

## PC에서 실행

Linux와 Python 3.12를 기준으로 한다. 카메라와 보드 없이 저장소에 포함된 영상과 ONNX 모델을 사용한다.

```bash
git clone --branch main https://github.com/hwayou/jonghap-project-2.git
cd jonghap-project-2
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[replay,cpu-inference,hud]'
./run demo
```

영상 시각으로 **8~10초** 부근에서 황색 신호와 판정 변화를 확인할 수 있다. 기본 동기 모드는 각 프레임의 추론을 기다리므로 실제 재생에는 더 오래 걸릴 수 있다. 화면이 없는 환경에서는 `./run demo --no-window --frames 3`으로 설치와 추론을 점검한다.

| 실행 환경 | 입력과 속도 | 추론과 화면 | 가이드 |
| --- | --- | --- | --- |
| PC · `./run demo` | MP4 · FlexiNet | ONNX Runtime CPU · SDL 창 | [영상 변경과 HUD 읽기](docs/guides/desktop.md) |
| TDA4VM SK · `./run` | D435i · IMU 적분 | TIDL · KMS/HDMI | [보드 준비](docs/guides/board.md) · [주행 기록](docs/guides/road-test.md) |

## 저장소 구성

| 경로 | 내용 |
| --- | --- |
| [src/dilemma_zone/](src/dilemma_zone/) | [판정 규칙](src/dilemma_zone/domain/), [유스케이스와 포트](src/dilemma_zone/application/), [장치·모델·출력 어댑터](src/dilemma_zone/adapters/) |
| [configs/](configs/) | [PC 재생](configs/desktop.toml) 및 [보드 실행](configs/board.toml) 설정 |
| [models/](models/README.md) · [fixtures/video/](fixtures/video/) | 모델 출처와 입출력, TIDL 산출물, 재생용 샘플 |
| [docs/architecture/](docs/architecture/overview.md) | 데이터 흐름, 판정식, [편집용 설계 도면](docs/architecture/driving-system.drawio) |
| [docs/evaluation/](docs/evaluation/) | 추론 최적화 실험과 실차 주행 집계 |
| [tests/](tests/) · [개발 가이드](CONTRIBUTING.md) | 단위·통합 테스트, CPU 재생 검증과 개발 절차 |

## 팀과 역할

| 팀원 | 주요 담당 |
| --- | --- |
| [오효택](https://github.com/namjinss) | 팀장, 보드 환경과 카메라·IMU 입력, 보드 실행 점검 |
| [김성애](https://github.com/ksaeae) | 모델·데이터 조사와 선정, 인식 모델 실험과 비교 |
| [이화유](https://github.com/hwayou) | 애플리케이션 구조와 판정 로직, 모델 변환과 보드 추론 최적화 |

[보드 앱 v1 릴리스](https://github.com/hwayou/jonghap-project-2/releases/tag/v1) · [설계 결정 기록](docs/architecture/hexagonal-architecture.md) · [모델과 참고 자료](models/README.md)
