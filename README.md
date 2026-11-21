# jonghap-project-2

## 실행 흐름

Python 3.12 이상에서 `./run --frames 12`로 합성 프레임과 판정 결과를 확인할 수 있습니다.

```mermaid
flowchart LR
    entry["./run"] --> setup["설정 읽기·어댑터 조립"]
    config["config.toml"] --> setup
    setup --> capture["프레임 캡처"]
    capture --> video["원본 프레임 출력"]
    capture --> analysis["관측 수집 → 추론 → 판정"]
    analysis --> status["알림·주행상태 출력"]
```

실행 진입점은 `headless.py`입니다. 설정을 읽어 `adapter_factory.py`에서 구현을 연결하고,
`streaming.py`에서 캡처와 분석을 실행합니다. 기본 모드는 원본 프레임을 별도 작업에서 내보냅니다.
`--sync`를 쓰면 프레임마다 분석을 마친 뒤 출력합니다. [실행 진입점](src/dilemma_zone/headless.py) · [실시간 실행부](src/dilemma_zone/adapters/inbound/streaming.py)

### 설정 파일 읽는 법

| 항목 | 역할 |
| --- | --- |
| `[adapters]` | 이번 실행에서 사용할 Python 구현을 `모듈:클래스` 또는 `모듈:팩터리`로 지정합니다. `camera`에는 `fixtures/video/sample01.mp4`처럼 영상 경로도 쓸 수 있습니다. |
| `[models]` | 가중치를 읽는 팩터리에 같은 키의 파일 경로를 전달합니다. 예를 들어 `[adapters].traffic`의 팩터리는 `[models].traffic`을 받습니다. 상대 경로의 기준은 설정 파일입니다. |
| `[adapter_options.<역할>]` | 장치 번호 등 해당 어댑터에 필요한 옵션을 지정합니다. |

`traffic`은 신호등 추론, `stopline`은 정지선 추론, `speed`는 속도 관측 역할입니다.
모델 파일은 `models/` 아래에 역할별로 두고 샘플 영상은 `fixtures/video/`에 둡니다.
기본 설정에 선택된 모의 구현은 자체 관측을 사용합니다. [실행 설정](config.toml) · [설치 어댑터 연결](docs/board-integration.md)

## 앱 코어

하드웨어 수집, 모델 추론, 판정·상태 갱신, 알림 전달, 상태 출력을 별도 유스케이스로 둡니다. 불변 주행상태(`DrivingState`)의 `hardware`에는 속도·최신 IMU 관측을, `perception`에는 모델 결과를 보관합니다. 원본 영상·IMU 시계열은 별도 입력 버퍼에서 공유합니다. 정지·통과 결과를 경고 여부로 바꾸는 알림 정책은 내부 도메인 로직입니다.

| 위치 | 책임 |
| --- | --- |
| [설계 문서](docs/application-design.md) | 경계·유스케이스·관측과 판정 계약·미정 정책 |
| [application/ports/inbound.py](src/dilemma_zone/application/ports/inbound.py) | 수집·추론·판정·알림·출력의 독립 실행 진입점 |
| [application/ports/](src/dilemma_zone/application/ports/) | 기능별 아웃바운드 호출 계약(`port.py`)과 전달 데이터(`dto.py`) |
| [application/ports/common/dto.py](src/dilemma_zone/application/ports/common/dto.py) | 여러 포트가 공유하는 시각·관측·주행 맥락·전달 결과 |
| [application/driving_state.py](src/dilemma_zone/application/driving_state.py) | 불변 주행상태·딜레마존 결정과 현재 판정의 유효성 확인 |
| [application/policies.py](src/dilemma_zone/application/policies.py) | 판정 계산·관측 검증·알림 반복에 사용하는 정책 설정 |
| [application/state_store.py](src/dilemma_zone/application/state_store.py) | `DrivingStateStore`의 상태 보관·스냅샷·버전 갱신 |
| [application/inference_input_buffer.py](src/dilemma_zone/application/inference_input_buffer.py) | 영상·IMU 공유, 용량 제한, 모델별 완료 경계와 입력 해제 |
| [application/observation_validation.py](src/dilemma_zone/application/observation_validation.py) | 관측의 세션·시계·유효기간·수치 검증 |
| [use_cases/collect_hardware.py](src/dilemma_zone/application/use_cases/collect_hardware.py) | UC-01A: 입력 취득·버퍼 보관과 하드웨어 관측 갱신 |
| [use_cases/infer_models.py](src/dilemma_zone/application/use_cases/infer_models.py) | UC-01B: 같은 입력으로 두 모델 호출, 결과 취합과 모델 관측 갱신 |
| [use_cases/decide_dilemma_zone.py](src/dilemma_zone/application/use_cases/decide_dilemma_zone.py) | UC-02: 관측 검증, 외부 판정 포트·내부 알림 정책 호출, 결과 반영 |
| [use_cases/deliver_notification.py](src/dilemma_zone/application/use_cases/deliver_notification.py) | UC-03: 알림 전달·반복 제어와 처리 결과 기록 |
| [use_cases/output_driving_state.py](src/dilemma_zone/application/use_cases/output_driving_state.py) | UC-04: 상태 출력과 처리 결과 기록 |
| [domain/notification_policy.py](src/dilemma_zone/domain/notification_policy.py) | 정지·통과 네 조합과 판단불가를 요구 알림 상태로 변환 |
| [adapters/inbound/runtime.py](src/dilemma_zone/adapters/inbound/runtime.py) | 수집·추론의 별도 실행 진입점과 순차 데모 실행 |
| [adapters/outbound/](src/dilemma_zone/adapters/outbound/) | 실제 관측·알고리즘·장치 어댑터를 추가할 위치 |
| [adapters/simulation.py](src/dilemma_zone/adapters/simulation.py) | 시험 입력·시각·판정 결과 주입, 메모리 알림·출력·근거 어댑터 |
| [settings.py](src/dilemma_zone/settings.py), [config.toml](config.toml) | 앱 실행 설정 로드와 어댑터 선택 |
| [adapter_factory.py](src/dilemma_zone/adapter_factory.py) | 설정 이름으로 포트별 어댑터 생성, `AdapterBindings`로 전달 |
| [bootstrap.py](src/dilemma_zone/bootstrap.py) | 설정 로드 → 어댑터 선택 → 공통 앱 조립 → 한 번 실행 |
| [demo.py](src/dilemma_zone/demo.py) | 공통 앱 조립을 사용해 네 판정 조합 실행 |

### 포트와 DTO 위치

아웃바운드 포트는 기능별 디렉터리의 `port.py`에 두고, 해당 기능의 전달 데이터는
같은 디렉터리의 `dto.py`에 둡니다. 공통 타입은 `ports/common/dto.py`에서 공유합니다.
시각·속도 포트는 공통 DTO만 사용하므로 별도의 `dto.py`를 두지 않습니다.

| 기능 | 포트 | 전용 DTO |
| --- | --- | --- |
| 현재 시각 | [clock/port.py](src/dilemma_zone/application/ports/clock/port.py) | 공통 `TimePoint` 사용 |
| 자차 속도 | [speed/port.py](src/dilemma_zone/application/ports/speed/port.py) | 공통 `Observation[float]` 사용 |
| RGB·depth 입력 | [camera/port.py](src/dilemma_zone/application/ports/camera/port.py) | [camera/dto.py](src/dilemma_zone/application/ports/camera/dto.py) |
| IMU 입력 | [imu/port.py](src/dilemma_zone/application/ports/imu/port.py) | [imu/dto.py](src/dilemma_zone/application/ports/imu/dto.py) |
| 모델 추론 | [model_inference/port.py](src/dilemma_zone/application/ports/model_inference/port.py) | [model_inference/dto.py](src/dilemma_zone/application/ports/model_inference/dto.py) |
| 감속도 정책 | [deceleration_policy/port.py](src/dilemma_zone/application/ports/deceleration_policy/port.py) | [deceleration_policy/dto.py](src/dilemma_zone/application/ports/deceleration_policy/dto.py) |
| 정지·통과 조건 계산 | [dilemma_zone_conditions/port.py](src/dilemma_zone/application/ports/dilemma_zone_conditions/port.py) | [dilemma_zone_conditions/dto.py](src/dilemma_zone/application/ports/dilemma_zone_conditions/dto.py) |
| 알림 전달 | [notification/port.py](src/dilemma_zone/application/ports/notification/port.py) | [notification/dto.py](src/dilemma_zone/application/ports/notification/dto.py) |
| 상태 출력 | [output/port.py](src/dilemma_zone/application/ports/output/port.py) | [output/dto.py](src/dilemma_zone/application/ports/output/dto.py) |
| 근거 기록 | [evidence/port.py](src/dilemma_zone/application/ports/evidence/port.py) | [evidence/dto.py](src/dilemma_zone/application/ports/evidence/dto.py) |

앱의 상태·결정은 `driving_state.py`, 상태 저장소는 `state_store.py`, 정책 설정은
`policies.py`에 둡니다. 수집 데이터를 버퍼에 전달하는 내부 묶음인 `SensorInputs`는
`inference_input_buffer.py`에 둡니다. 알림·출력·기록 DTO는 상태를 참조하지만,
상태는 해당 요청 DTO를 참조하지 않습니다.

### 실행과 검증

Python 3.12 이상을 사용합니다. 합성 입력으로 실행하거나 unittest를 돌릴 때는 Python 표준 라이브러리만 사용합니다.

```bash
# 기본 TOML 설정에 따라 한 번 실행
PYTHONPATH=src python3 -B -m dilemma_zone.bootstrap

# synthetic 관측과 주입한 판정 결과로 네 조합 실행
PYTHONPATH=src python3 -B -m dilemma_zone.demo

# 정책·유스케이스·실패·버전·동시 호출 검증
PYTHONPATH=src python3 -B -m unittest discover -s tests -v
```

개발 도구를 사용할 수 있는 환경에서는 다음 검사도 실행합니다.

```bash
ruff check src tests
ruff format --check src tests
mypy src tests
```

### 정책과 IMU 설정

감속도는 `[deceleration_policy]`에서 값(`deceleration_mps2`)·버전·출처·적용 조건을 함께 설정합니다. 기본 고정 어댑터는 [FHWA Traffic Signal Timing Manual, 5.3.2절](https://ops.fhwa.dot.gov/publications/fhwahop08024/chapter5.htm)의 황색신호 대응 기준 10 ft/s²를 3.048 m/s²로 환산한 정책을 반환합니다. 노면·경사·차량별 제동 능력을 추정하거나 보장하는 값은 아닙니다. `applicability`는 명시한 가정이며 센서로 확인한 적용 여부가 아닙니다.

`[adapters].deceleration_policy`에서 감속도 정책 구현을 선택합니다. 외부 알고리즘은 `request.deceleration_policy.deceleration_mps2`를 읽고, 결과의 `deceleration_policy_version`에 요청한 정책 버전을 반환합니다.

[application]의 `imu_enabled`를 `false`로 바꾸면 IMU 어댑터를 생성하지 않고 두 모델에 RGB·depth 프레임과 빈 IMU 표본 튜플을 전달합니다. `true`(생략 시 기본값)에서는 프레임과 대응하는 IMU 표본이 준비되면 추론합니다. IMU의 효과를 비교할 때는 같은 기록을 두 설정으로 실행하고 두 실행에 모두 포함된 프레임을 비교합니다.

### 보드에서 화면 없이 실행

`./run`은 저장소 루트의 [config.toml](config.toml)에서 입력을 선택해 프레임을 최대 60장 캡처합니다. 기본값인 합성 입력은 Python 3.12 이상에서 바로 실행할 수 있습니다.
프레임 로그는 표준 오류, 판정과 추론 결과는 표준 출력에 JSON 한 줄씩 기록합니다.

```bash
./run --frames 12 --snapshots board-frames > states.jsonl 2> frames.jsonl
```

기본 모드는 캡처와 원본 영상 출력을 추론과 별도 작업에서 진행합니다. `--sync`는
프레임마다 분석을 끝낸 뒤 출력합니다. [출력 검증 기준과 설치 어댑터 연결 방법](docs/board-integration.md)을 확인할 수 있습니다.

### 현재 구현의 계약

- **하드웨어 수집:** RGB·depth 프레임은 `ReadCameraFramesPort`, IMU 표본은 `ReadImuSamplesPort`, 속도는 `ReadSpeedObservationPort`로 각각 받습니다. 카메라·IMU 포트의 빈 튜플은 새 데이터가 없음을 뜻합니다. 한쪽 센서 조회가 실패해도 나머지 센서와 속도는 수집합니다. 영상·IMU는 `inference_input_buffer`에 보관합니다. 속도 포트의 `None`은 새 표본이 없음을 뜻하며 이전 관측 시각을 유지합니다. 명시적 취득 불가와 조회 예외는 이전 속도로 대체하지 않습니다. 실제 GPS 속도계 어댑터는 후속 작업입니다.
- **카메라 입력:** `CameraFrame`은 공통 촬영 메타데이터와 `RgbImage`·`DepthImage`를 묶습니다. 카메라 어댑터가 촬영 시각을 대응시키고 depth를 원본 RGB 픽셀에 정렬하며, 적용한 보정정보는 `meta.calibration_id`로 참조합니다. 두 영상의 크기가 다르거나 보정정보 참조가 없으면 입력을 거절합니다. 깊이는 행 우선·패딩 없는 uint16 little-endian 바이트이며 `scale_m`을 곱하면 광축 방향 깊이(m)가 됩니다. 원시값 0은 측정 불가입니다. RGB·depth는 버퍼와 모델 호출에서 같은 묶음으로 보관·전달·해제합니다. 실제 정지선 선택·거리 계산은 모델 어댑터의 후속 구현 범위입니다.
- **모델 추론:** `ModelInferencePort`를 구현한 두 모델에 같은 불변 `ModelInput`을 전달합니다. 현재는 순차 호출하고, 모델 ID·입력 순번·프레임 ID·입력 시각이 대응하는 결과만 반영합니다. 실패한 모델의 과거 결과를 새 입력에 섞지 않으며, 실패·관측 충돌 시 UC-02는 판단불가로 처리합니다.
- **입력 버퍼:** 프레임·IMU 수, 동시 처리 입력 수와 IMU 조회 구간은 생성자에 주입합니다. 한도 도달 시 새 입력을 거절하고 수집 실패 사유에 기록합니다. 대기 프레임이 없을 때 IMU는 최근 표본만 용량 내에서 유지합니다. 모델별 연속 사용 종료·폐기 지점 중 가장 이른 지점까지 프레임을 해제하며, 중복 완료를 거절합니다. 대응 IMU가 아직 도착할 수 있으면 추론을 기다립니다. 순서대로 수용한 IMU 시각이 프레임 시각을 지났고 조회 구간에 표본이 없는 미사용 프레임은 폐기합니다. `frame_discarded_no_imu` 사유를 수집 근거에 남기고 모든 모델의 해제 경계에 반영해 이후 정상 프레임을 처리합니다. 사용 중인 프레임은 폐기하지 않습니다. 버퍼 포화 상태에서 복구한 수집 주기의 새 프레임은 기존 용량 정책에 따라 거절될 수 있으나, 폐기 후 다음 입력부터 다시 수용합니다.
- **입력 검증:** 세션·진행 방향·대상·시계 대응·미래 시각·유효기간·허용 시차를 확인합니다. 모델 결과의 관측 시각뿐 아니라 실제 입력 프레임의 시각도 검사합니다. 필수 입력이 부족하면 판정 알고리즘을 호출하지 않습니다. 시간 보정이나 외삽은 수행하지 않습니다.
- **판정 주입:** `CalculateDilemmaZoneConditionsPort`는 정지·통과 조건을 반환합니다. 앱 코어에는 정지거리 수식이나 추론 모델을 구현하지 않았습니다. 데모 알고리즘은 지정한 결과만 반환합니다.
- **감속도 정책:** UC-02는 관측 검증과 판정 구간 확인 후 `ReadDecelerationPolicyPort.read_policy(context)`를 한 번 호출합니다. `FixedDecelerationPolicyAdapter`가 반환한 불변 `DecelerationPolicy`를 계산 입력에 넣고, 계산 결과의 정책 버전도 대조합니다. 현재 IMU 가속도와 계산에 가정하는 양수 감속도를 구분합니다. 조회 실패·잘못된 반환값은 `deceleration_policy_failed`로 기록하고 판단불가로 처리합니다. 정책은 `decision.request`를 통해 알림·출력·근거 기록에 보존되며 콘솔에도 표시됩니다.
- **버전 대응:** 하드웨어·모델 영역은 별도 갱신 연산과 버전을 사용합니다. UC-02는 두 영역의 읽기 전용 `observations`를 사용합니다. 원본 입력이나 판정에 사용하지 않는 최신 IMU만 바뀌면 판정을 무효화하지 않습니다. 새 프레임의 모델 결과를 반영하거나 판정 입력·모델 실패 상태가 바뀌면 관측 버전을 갱신하고, 과거 판정을 현재 결과로 사용하지 않습니다.
- **알림 전달:** 같은 접근·신호 사건·알림 상태의 성공한 전달은 주입한 반복 정책으로 제어합니다. 실패 재시도에는 같은 `delivery_key`를 사용하며, 어댑터가 이를 중복 제거에 사용합니다. 판단불가는 별도 상태로 전달하고 실제 표현은 어댑터에서 정합니다.
- **상태·기록:** 각 유스케이스는 독립적으로 호출할 수 있습니다. 주행상태는 메모리에 보관하고, 외부 호출 동안 상태 잠금을 유지하지 않습니다. 판정·알림·출력·근거 기록의 실패를 구분합니다. 전달 계약의 `state_version`은 처리에 사용한 전체 주행상태 버전입니다.

### 후속 확정 범위

[#51](https://github.com/hwayou/jonghap-project-2/issues/51)은 초기 구현 단계이며 다음 작업이 남아 있습니다.

- 실제 카메라·IMU·GPS 속도계, AI 모델 두 개, 딜레마존 알고리즘과 출력 어댑터 연결. 입력·모델 결과 DTO는 현재 흐름을 연결하기 위한 초기 계약이며 최종 필드는 담당자와 확정합니다.
- [#63](https://github.com/hwayou/jonghap-project-2/issues/63)에서 유효기간·허용 시차·복구 한계·반복 주기·판정 매개변수와 출처 확정. 생성자에 값을 주입하며 내장 실차 기준값은 없습니다.
- 현재 빨강·초록, 황색시간 종료, 정지선 도달은 판정 구간 밖으로 처리합니다. 확인된 황색 시작 시각이 없는 최초 관측은 판단불가입니다. 이 초기 동작과 지연 결과 폐기·복구 시간 제한은 #63의 정책 확정 시 재검토합니다.
- 실시간 IMU·속도의 독립 수집 주기, 알림 전달과 장치 호출의 시간 제한·재시도·취소 구성. 보드 검증 실행기의 분석 작업자는 프레임을 뽑을 때마다 수집부터 상태 출력까지 순차 호출합니다. 모델 어댑터는 동기 호출을 반환하거나 예외를 발생시키기 전에 해당 입력의 사용을 마쳐야 합니다.
- [#80](https://github.com/hwayou/jonghap-project-2/pull/80)의 원천 DTO와 앱 소유 관측 계약 사이의 변환 어댑터 검토. 현재 구현은 미병합 DTO 코드에 의존하지 않습니다.
- 실제 판정 어댑터를 연결한 DZ-AT-01~11 검증과 인식·추정·실차 성능 평가. 현재 시험은 synthetic 입력과 주입한 알고리즘 결과로 앱의 동작을 검증합니다.
