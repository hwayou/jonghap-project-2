# 딜레마존 판정 앱

황색 신호가 켜졌을 때 차량이 정지선 앞에 멈출 수 있는지, 황색 신호가 끝나기 전에 정지선을 통과할 수 있는지 판단하는 앱입니다. 기본 설정에서는 샘플 영상을 재생하고 신호등·정지선 검출과 영상 속도 추정을 CPU에서 실행합니다. 실제 차량에서 판정하려면 차량 속도, 주행 방향에 맞는 신호, 정지선까지의 거리, 황색 신호의 지속 시간 등을 알아야 합니다.

[샘플 실행](#샘플-영상으로-실행하기) · [입력과 모델 설정](#입력과-모델-설정) · [앱 코어](#앱-코어) · [개발 및 검증](#개발-및-검증) · [남은 작업](#남은-작업)

## 샘플 영상으로 실행하기

Linux와 Python 3.12 이상이 필요합니다. 저장소 최상위 디렉터리에서 다음 순서로 실행합니다.

1. 샘플 영상 `fixtures/video/sample01.mp4`와 신호등·정지선·속도 ONNX 모델 파일을 준비합니다. 설정 파일의 `[models]`에서 세 모델의 경로를 지정합니다. [실행 설정](config.toml)
2. 가상 환경을 만들고 영상 재생과 CPU 추론에 필요한 패키지를 설치합니다.

   ```bash
   python3 -m venv .venv
   .venv/bin/python -m pip install -e '.[replay,cpu-inference]'
   ```

3. 화면을 연결하지 않고 영상에서 최대 12프레임을 읽습니다. `--frames`를 생략하면 최대 60프레임을 읽습니다.

   ```bash
   ./run --frames 12
   ```

출력된 JSON의 `models` 목록에서 `traffic`과 `stopline`을 찾으면 두 모델의 실행 결과를 확인할 수 있습니다. 각 항목의 `frame_id`는 모델이 분석한 프레임의 식별자입니다. 기본 설정에서는 정지선 거리 등 필수 관측값이 없어 모델이 정상적으로 실행돼도 `judgement`는 `undetermined`(판단불가)입니다.

### 프레임과 판정 결과 확인하기

기본 영상 추정 모드에서는 원본 영상 출력, 신호등 검출, 정지선 검출, 속도 추정이 각각 별도 워커에서 실행됩니다. 검출에 동시에 투입하는 프레임 수는 `[buffer].max_in_flight`로 제한합니다. 한도에 도달하면 원본 출력은 계속하고, 자리가 생길 때 최신 캡처를 검출에 투입합니다. 분석하는 동안 다음 프레임이 들어오면 일부 프레임을 건너뛸 수 있습니다. 프레임 한 장을 분석할 때마다 그 영상을 출력하려면 `--sync`를 사용합니다.

```bash
./run --frames 12 --sync --snapshots board-frames > states.jsonl 2> frames.jsonl
```

| 결과 | 확인할 내용 |
| --- | --- |
| `states.jsonl` (표준 출력) | 판정과 알림 상태, 모델 버전, 입력 프레임 ID, 추론 오류 |
| `frames.jsonl` (표준 오류) | 출력한 프레임의 순번과 ID, 촬영 시각과 출력 시각. 실행 환경에 따라 라이브러리 경고도 함께 기록됩니다. |
| `board-frames/` | 원본 RGB 영상을 PPM으로 저장한 파일. `--snapshots`에는 아직 없는 디렉터리 이름을 지정합니다. |
| `output/evidence/observations.jsonl` | 속도·IMU 관측값과 출처, 신호등 검출 상자, 정지선·횡단보도 마스크의 픽셀 수. 기록은 실행할 때마다 추가되며 `run_id`로 구분합니다. |

## 입력과 모델 설정

[config.toml](config.toml)에서 장치나 모델을 앱에 연결하는 코드(어댑터)를 선택합니다. 영상과 모델 파일의 상대 경로는 설정 파일이 있는 디렉터리를 기준으로 합니다.

| 설정 항목 | 쓰는 방법 |
| --- | --- |
| `[adapters]` | 역할별로 `모듈:클래스` 또는 `모듈:팩터리`를 지정합니다. `camera`에는 영상 경로도 쓸 수 있습니다. `traffic`은 신호등 모델, `stopline`은 정지선 모델, 속도 어댑터는 두 모드 모두 `speed`에 지정합니다. |
| `[models]` | 모델 파일 경로를 지정합니다. 예를 들어 `traffic`에 적은 경로는 신호등 어댑터를 만들 때 전달합니다. |
| `[adapter_options.<역할>]` | 장치 번호나 관측 기록 경로처럼 해당 어댑터에 필요한 값을 지정합니다. |

기본 재생 설정은 `[models].speed`에 지정한 FlexiNet으로 속도를 추정합니다. 영상 시각 기준 0.5초 간격으로 13장이 쌓이면 가운데 프레임의 속력을 `speed_mps`에 표시합니다. 30fps 샘플에서 첫 추정값(영상 3초 시점)을 보려면 `./run --frames 211`로 실행합니다. 속도 추정 기록은 `estimate_speed`에서 확인할 수 있습니다. `[models]`에서 `speed = ""`로 비우거나 이 항목을 생략하면 센서 조회 모드가 됩니다. 기본 어댑터는 미연결 상태에서 속도를 `null`로 반환합니다. 실물 센서가 있으면 `[adapters].speed`에 센서 팩터리를 지정합니다.

샘플 실행에서는 관성 측정 장치(IMU)를 사용하지 않습니다. `[application]`의 `imu_enabled` 값에 따라 두 모델이 받는 입력이 달라집니다.

| 값 | 추론에 쓰는 입력 |
| --- | --- |
| `false` (저장소 설정) | RGB·깊이 영상과 빈 IMU 표본 튜플을 전달합니다. IMU 어댑터는 생성하지 않습니다. |
| `true` (항목을 생략했을 때) | 프레임과 그 촬영 시각에 해당하는 IMU 표본이 모두 준비되면 함께 전달합니다. |

IMU가 결과에 미치는 영향을 살펴보려면 같은 기록을 두 설정으로 실행한 뒤, 두 실행에 모두 포함된 프레임을 비교합니다. 실제 장치와 모델 패키지를 연결하는 방법은 [보드 실행 안내](docs/board-integration.md)를 참고하세요.

## 앱 코어

`./run`은 설정을 읽고 어댑터를 연결한 뒤 프레임을 읽기 시작합니다. [실행 진입점](src/dilemma_zone/headless.py) · [어댑터 생성](src/dilemma_zone/adapter_factory.py) · [영상 처리](src/dilemma_zone/adapters/inbound/runtime.py)

```mermaid
flowchart LR
    capture["카메라 수집"] --> state["DrivingState"]
    state --> video["View: 원본 영상과 HUD"]
    state --> collect["검출 입력 선택·센서 관측 수집"]
    capture --> speed["영상 모드에서 속도 추정"]
    speed --> decide
    collect --> infer["신호등·정지선 추론"]
    infer --> state
    speed --> state
    infer --> decide["정지·통과 조건 판정"]
    decide --> notify["알림 전달"]
    notify --> output["주행 상태 출력"]
```

각 단계는 독립적으로 호출할 수 있습니다. 보드 실행기는 분석할 프레임을 고를 때마다 아래 다섯 단계를 순서대로 실행합니다. [단계별 호출 인터페이스](src/dilemma_zone/application/ports/inbound.py) · [실행 코드](src/dilemma_zone/adapters/inbound/runtime.py)

| 단계 | 하는 일 |
| --- | --- |
| [UC-01A 센서 입력 수집](src/dilemma_zone/application/use_cases/collect_hardware.py) | 영상과 IMU 표본을 버퍼에 보관하고 속도와 최신 IMU 관측값을 갱신합니다. |
| [UC-01B 모델 추론](src/dilemma_zone/application/use_cases/infer_models.py) | 신호등과 정지선 전용 워커에 같은 입력을 전달합니다. 두 결과와 실패 사유를 프레임별로 모아서 입력 순서대로 기록합니다. |
| [UC-02 딜레마존 판정](src/dilemma_zone/application/use_cases/decide_dilemma_zone.py) | 관측값과 판정 구간을 확인하고 정지·통과 조건을 계산합니다. [알림 정책](src/dilemma_zone/domain/notification_policy.py)에 따라 경고·해제·판단불가 중 어떤 알림을 보낼지 정합니다. |
| [UC-03 알림 전달](src/dilemma_zone/application/use_cases/deliver_notification.py) | 현재 판정과 이전 전달 결과를 확인해 필요한 알림을 보내고 성공 여부를 기록합니다. |
| [UC-04 주행 상태 출력](src/dilemma_zone/application/use_cases/output_driving_state.py) | 현재 주행 상태를 출력하고 처리 결과를 기록합니다. |

### 포트와 DTO 위치

포트는 앱이 장치나 알고리즘에 무엇을 요청할 수 있는지 정의합니다. DTO는 그때 주고받는 데이터의 형식입니다. 기능별 디렉터리에는 호출 방법을 담은 `port.py`와 필요한 경우 전용 `dto.py`가 있습니다. 시각과 속도 관측의 반환 형식은 [공통 DTO](src/dilemma_zone/application/ports/common/dto.py)를 사용합니다.

| 기능 | 포트 | 전달 데이터 |
| --- | --- | --- |
| 현재 시각 | [clock/port.py](src/dilemma_zone/application/ports/clock/port.py) | 공통 `TimePoint` |
| 차량 속도 | [speed/port.py](src/dilemma_zone/application/ports/speed/port.py) | 센서 조회와 영상 추정 모두 `Observation[float]`를 반환합니다. 영상 추정은 [SpeedEstimationInput](src/dilemma_zone/application/ports/speed/dto.py)을 받습니다. |
| RGB·깊이 영상 | [camera/port.py](src/dilemma_zone/application/ports/camera/port.py) | [camera/dto.py](src/dilemma_zone/application/ports/camera/dto.py) |
| IMU 표본 | [imu/port.py](src/dilemma_zone/application/ports/imu/port.py) | [imu/dto.py](src/dilemma_zone/application/ports/imu/dto.py) |
| 모델 추론 | [model_inference/port.py](src/dilemma_zone/application/ports/model_inference/port.py) | [model_inference/dto.py](src/dilemma_zone/application/ports/model_inference/dto.py) |
| 감속값 조회 | [deceleration/port.py](src/dilemma_zone/application/ports/deceleration/port.py) | [deceleration/dto.py](src/dilemma_zone/application/ports/deceleration/dto.py) |
| 정지·통과 조건 계산 | [dilemma_zone_conditions/port.py](src/dilemma_zone/application/ports/dilemma_zone_conditions/port.py) | [dilemma_zone_conditions/dto.py](src/dilemma_zone/application/ports/dilemma_zone_conditions/dto.py) |
| 알림 전달 | [notification/port.py](src/dilemma_zone/application/ports/notification/port.py) | [notification/dto.py](src/dilemma_zone/application/ports/notification/dto.py) |
| 주행 상태 출력 | [output/port.py](src/dilemma_zone/application/ports/output/port.py) | [output/dto.py](src/dilemma_zone/application/ports/output/dto.py) |
| 근거 기록 | [evidence/port.py](src/dilemma_zone/application/ports/evidence/port.py) | [evidence/dto.py](src/dilemma_zone/application/ports/evidence/dto.py) |

### 센서와 모델을 연결할 때 지킬 규칙

- 카메라나 IMU가 **빈 튜플**을 반환하면 새 데이터가 없다는 뜻입니다. 한 센서의 조회가 실패해도 나머지 입력은 수집합니다. 속도 포트가 `None`을 반환하면 이전 속도와 관측 시각을 유지합니다. 속도를 얻을 수 없다고 명시하거나 조회 중 예외가 발생하면 이전 값을 대신 쓰지 않습니다.
- **카메라 어댑터**는 촬영 시각이 대응하는 RGB 영상과 깊이 영상을 하나의 `CameraFrame`에 담습니다. 깊이 영상의 픽셀을 원본 RGB 영상에 맞추고 두 영상의 크기를 일치시켜야 합니다. 보정 정보의 식별자는 `meta.calibration_id`에 넣습니다. 깊이는 패딩 없이 행 순서로 저장한 리틀 엔디언 `uint16` 값입니다. 여기에 `scale_m`을 곱하면 광축 방향 깊이(m)가 되며, 원시값 0은 측정할 수 없다는 뜻입니다.
- 두 **모델 어댑터**는 같은 불변 입력(`ModelInput`)을 받습니다. 각 어댑터는 값을 반환하거나 예외를 일으키기 전에 입력 사용을 마쳐야 합니다. 앱은 모델 ID, 입력 순번, 프레임 ID와 시각이 일치하는 결과만 반영합니다. 모델 실행에 실패하거나 관측값이 서로 충돌하면 이전 결과를 재사용하지 않고 판단불가로 처리합니다.

<details>
<summary>입력 버퍼의 용량과 프레임 해제 규칙</summary>

버퍼는 수집한 영상과 IMU 표본을 `SensorInputs`로 받습니다. 프레임 수, IMU 표본 수, 동시에 처리할 입력 수, IMU 표본을 찾을 시간 범위는 버퍼를 만들 때 정합니다. 저장 공간이 차면 새 입력을 거절하고 사유를 기록합니다. 대기 프레임이 없을 때는 가장 오래된 IMU 표본을 새 표본으로 교체합니다.

두 모델이 모두 사용을 마쳤거나 폐기한 프레임은 앞선 순번부터 해제합니다. 같은 모델이 같은 입력의 사용 완료를 두 번 알리면 두 번째 요청을 거절합니다. IMU를 사용할 때는 프레임에 대응하는 표본이 도착할 때까지 기다립니다. 새로 받은 IMU 표본의 시각이 프레임 시각을 지났는데도 조회 구간에 표본이 없으면, 아직 쓰지 않은 프레임만 폐기하고 `frame_discarded_no_imu`를 기록합니다. 버퍼가 가득 찼다면 폐기와 같은 수집 주기에 들어온 새 프레임도 거절될 수 있습니다. [입력 버퍼 구현](src/dilemma_zone/application/inference_input_buffer.py)

</details>

### 판정과 알림 기준

- **관측값을 검증할 때**는 세션, 진행 방향, 대상, 시계 기준이 맞는지 확인합니다. 모델의 관측 시각과 실제 입력 프레임의 시각을 모두 검사해 미래 시각이거나 유효기간이 지난 값, 허용 시차를 벗어난 값을 걸러냅니다. 필수 입력이 부족하면 시각을 보정하거나 값을 외삽하지 않고 판단불가로 처리합니다. [검증 코드](src/dilemma_zone/application/observation_validation.py)
- 신호가 빨강·초록이거나 황색 시간이 끝났거나 차량이 정지선에 도달하면 **판정 구간 밖**으로 처리합니다. 첫 관측이 이미 황색이고 언제 황색으로 바뀌었는지 확인할 수 없으면 판단불가입니다.
- 기본 어댑터 `FixedDecelerationAdapter`는 차량이 황색 신호에서 **3.048 m/s²**로 일정하게 감속한다고 가정합니다. 어댑터는 이 값의 출처와 버전, 적용 조건을 함께 제공합니다. [FHWA Traffic Signal Timing Manual 5.3.2절](https://ops.fhwa.dot.gov/publications/fhwahop08024/chapter5.htm)
- 같은 교차로 접근과 황색 신호에 대해 이미 전달한 알림은 **반복 정책**에 따라 다시 보낼지 정합니다. 전달에 실패하면 같은 `delivery_key`로 재시도해 어댑터가 중복을 걸러낼 수 있습니다. 판단불가는 별도 상태로 전달하며, 표시 방법은 어댑터가 정합니다.

<details>
<summary>감속값 조회와 주행 상태 버전</summary>

`[adapters].deceleration`에서 감속값을 제공할 어댑터를 선택합니다. UC-02는 관측값과 판정 구간을 확인한 뒤 `read_deceleration_value(context)`를 한 번 호출합니다. 조회에 실패하거나 반환값이 잘못되면 `deceleration_policy_failed`를 기록하고 판단불가로 처리합니다. 판정 어댑터(`KinematicConditions`)는 `request.deceleration_policy.deceleration_mps2`로 정지·통과 조건을 계산하고 요청에 쓰인 버전을 `deceleration_policy_version`에 담아 돌려줍니다. 앱은 버전을 대조하고 감속값과 근거를 `decision.request`에 보관해 알림, 출력, 근거 기록에 사용합니다.

수집기는 카메라에서 받은 불변 `CameraFrame`의 참조를 `DrivingState.latest_frame`에 저장하고 `frame_sequence`를 올립니다. View는 `render(state)`에서 이 스냅샷 하나로 원본 영상, 센서 관측, 추론 결과, 판정을 읽습니다. `state.frame_results`는 현재 영상의 프레임 ID와 일치하는 검출 결과를 제공합니다. 센서 속도와 영상 추정 속도는 선택된 공급원이 `state.speed`에 기록합니다. `hardware`에는 최신 IMU 표본과 수집 오류를, `perception`에는 검출 결과와 병합한 관측을 담습니다. 판정기는 `observations`에서 같은 속도 관측과 검출 관측을 함께 읽습니다. 새 프레임의 모델 결과, 판정 입력, 모델 실패 상태 중 하나가 바뀌면 관측 버전을 갱신하고 이전 판정을 더 이상 쓰지 않습니다. 원본 영상이나 판정에 쓰지 않는 최신 IMU만 바뀌면 기존 판정은 유효합니다. [주행 상태](src/dilemma_zone/application/driving_state.py) · [상태 저장소](src/dilemma_zone/application/state_store.py)

외부 장치나 알고리즘을 호출할 때는 상태 잠금을 풉니다. 판정·알림·출력·근거 기록은 각각 실패 사유를 남깁니다. 알림·출력·기록 요청은 주행 상태를 참조하고, `state_version`은 처리에 사용한 전체 주행 상태의 버전을 가리킵니다. [설계 문서](docs/application-design.md)

</details>

## 개발 및 검증

기본 설정으로 앱을 한 번 실행하거나, 모의 입력으로 정책과 처리 단계를 검증할 수 있습니다. 단위 테스트는 실패 처리, 상태 버전, 동시 호출도 확인합니다. [앱 구성과 실행](src/dilemma_zone/bootstrap.py) · [테스트용 입력과 출력](tests/simulation_fixtures.py)

```bash
# 기본 설정으로 한 번 실행
PYTHONPATH=src .venv/bin/python -B -m dilemma_zone.bootstrap

# 단위 테스트
PYTHONPATH=src .venv/bin/python -B -m unittest discover -s tests -v
```

개발 도구를 설치한 환경에서는 코드 형식과 타입도 검사할 수 있습니다.

```bash
ruff check src tests
ruff format --check src tests
mypy src tests
```

## 남은 작업

| 분야 | 다음 작업 |
| --- | --- |
| 실물 장치와 관측값 | 카메라·IMU·속도계·디스플레이를 연결합니다. 속도계로는 GPS를 우선 검토합니다. 신호등 검출 상자와 정지선 마스크에서 주행 방향에 맞는 신호와 정지선을 고르고, 정지선까지의 거리와 신호 주기를 판정에 연결합니다. [초기 구현 #51](https://github.com/hwayou/jonghap-project-2/issues/51) |
| 실차 판정 기준 | 현재 검증·판정·알림 매개변수는 개발용 설정입니다. 관측 유효기간과 허용 시차, 복구 시간 한계, 알림 반복 주기, 판정 매개변수와 출처를 확정해야 합니다. 판정 구간과 늦게 도착한 결과를 폐기하는 기준도 다시 검토합니다. [정책 설정 코드](src/dilemma_zone/application/policies.py) · [정책 논의 #63](https://github.com/hwayou/jonghap-project-2/issues/63) |
| 실시간 처리 | IMU와 속도를 독립적으로 읽는 주기를 정하고, 알림 전달과 장치 호출에 시간 제한·재시도·취소 처리를 구성합니다. |
| 데이터 형식 | 장치와 모델이 제공하는 데이터를 앱의 관측 형식으로 바꾸는 어댑터를 검토합니다. 앱은 현재 자체 관측 형식을 사용합니다. [DTO 초안 #80](https://github.com/hwayou/jonghap-project-2/pull/80) |
| 실차 검증 | 실제 관측값으로 DZ-AT-01~11을 검증하고, 인식·추정 성능과 실제 차량에서의 성능을 평가합니다. |
