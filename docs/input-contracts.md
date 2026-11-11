# #49 입력 DTO 초안

- 상태: **검토용 초안**, 스키마 `0.1-draft`
- 관련 작업: [#49](https://github.com/hwayou/jonghap-project-2/issues/49)
- 기준: [PRD 002](https://github.com/hwayou/jonghap-project-2/discussions/47)
- Python 정의: [contracts.py](../src/dilemma_zone/contracts.py)
- 예제: [생성 코드](../examples/input_contracts.py), [JSONL](../examples/input-contracts.jsonl)

신호등 검출 모델과 정지선 검출 모델이 영상에서 결과를 만들고, 동시에 카메라의 IMU를 수집하는 구성을 가정한다. 두 검출 모델은 각자 결과를 발행한다. IMU는 주행 추정 알고리즘이나 추후 영상·IMU 융합 모델에서 활용할 수 있도록 별도 입력으로 전달한다. 실제 모델의 입력·출력과 전처리는 담당자 검토 후 확정한다.

```mermaid
flowchart LR
    Image[ImageFrameDTO] --> Light[TrafficLightResultDTO]
    Image --> Line[StopLineResultDTO]
    IMU[ImuBatchDTO] --> Estimate[외부 주행 추정 알고리즘]
    Image --> Estimate
    Line --> Estimate
    Estimate --> Motion[MotionEstimateDTO]
    Light --> App[앱 인바운드 포트]
    Line --> App
    IMU --> App
    Motion --> App
    Context[DrivingContextDTO] --> App
```

이 그림은 연결 경계의 제안이다. 주행 추정을 검출 모델 안에서 할지, 별도 알고리즘으로 할지는 열어 둔다. DTO에는 추정에 사용한 레코드 ID를 남긴다.

## 1. DTO의 역할

| DTO | 생산자 | 전달하는 내용 |
| --- | --- | --- |
| `ImageFrameDTO` | 카메라·재생 어댑터 | 원본 프레임의 식별자·크기·시각·영상 참조 |
| `ImuBatchDTO` | IMU·재생 어댑터 | 각자의 시각을 가진 가속도·자이로 표본 목록 |
| `TrafficLightResultDTO` | 신호등 모델 어댑터 | 한 원본 프레임에서 검출한 신호등 후보와 등화 상태 |
| `StopLineResultDTO` | 정지선 모델 어댑터 | 한 원본 프레임에서 검출한 정지선 후보의 영상 좌표 |
| `DrivingContextDTO` | 방향 설정·대상 선택 어댑터 | 접근 ID, 직진·좌회전, 적용 신호등·정지선 선택 결과 |
| `MotionEstimateDTO` | 주행 추정 알고리즘·융합 모델 어댑터 | 같은 기준 시각의 속도·전방 가속도·거리·도달시간 |

DTO는 불변 `dataclass`로 표현한다. 배열은 `tuple`을 사용한다. 영상·IMU 수집, 추론, 대상 선택, 속도 계산과 판정 정책은 DTO를 생산하거나 소비하는 쪽의 책임이다.

## 2. 공통 출처와 식별자

`RecordMeta`에는 다음 정보를 기록한다. 모델 결과에서는 `ModelResultMeta.record`에 들어간다.

| 필드 | 의미 |
| --- | --- |
| `schema_version` | 현재 `0.1-draft`. 호환되지 않는 형식 변경 시 버전 변경 |
| `session_id` | 수집·재생 실행 ID. 시계·레코드·프레임의 범위를 구분 |
| `record_id` | 해당 세션에서 유일한 이벤트 ID |
| `producer.producer_id` | 센서 어댑터·모델 실행기·추정 알고리즘 식별자 |
| `producer.origin` | `live`: 실제 입력, `replay`: 기록 재생, `synthetic`: 시험값 주입 |
| `producer.version` | 생산 코드·모델의 버전 또는 해시. 미확정이면 `null` |
| `producer.configuration_id` | 입력 설정·모델 아티팩트·전처리·후처리 등을 재현할 설정의 ID |
| `producer.calibration_id` | 적용한 카메라·IMU·좌표·시각 보정 설정 ID. 미적용·미확정이면 `null` |
| `published_at` | 어댑터가 이 레코드를 발행한 시각. 관측 시각과 구분 |

참조 ID는 같은 `session_id` 안에서 해석한다. `frame_id`는 세션 안에서 유일하며 재처리해도 같은 원본 영상에는 같은 ID를 사용한다. 모델 결과의 `source_record_ids`에는 사용한 영상 레코드와, 실제 사용했다면 IMU 레코드의 ID도 기록한다.

모델별 전처리 설정에는 원본 스트림, 입력 크기, 색상 순서, 정규화, crop·resize·letterbox, IMU 사용 구간·리샘플링, 클래스 대응, 좌표 역변환과 후처리를 기록할 예정이다. 현재 실제 값은 미정이다.

## 3. 시각과 비동기 입력

`TimePoint`는 `{clock_id, ns}`다. `ns`는 0 이상의 정수 나노초이며, **같은 `clock_id`의 시각만 직접 비교**한다. 시계 ID에는 세션·장치 또는 호스트 시계의 구분을 포함한다. 장치 시각과 Unix 시각, 호스트 단조 시각은 각각 다르다.

각 영상·IMU 표본의 `SampleTime`에는 세 시각을 둔다.

| 필드 | 의미 |
| --- | --- |
| `source_at` | SDK·파일이 제공한 원천 관측 시각을 ns로 표현. 원래 시계 ID 유지 |
| `received_at` | 수집 어댑터가 해당 입력을 받은 호스트 시각 |
| `aligned_at` | 공통 시계로 변환한 관측 시각. 대응을 확보하지 못했으면 `null` |

원천 시각을 수신 시각으로 대체해 관측 시각처럼 사용하지 않는다. `aligned_at=null`인 입력은 동기화됐다고 간주할 수 없다. 시계 변환·오차·설정은 보정 기록에서 관리한다.

두 모델은 같은 `ImageFrameRef`를 사용하면서 서로 다른 시각에 결과를 발행할 수 있다. 완료 순서나 최신 수신값만으로 두 결과를 묶지 않고 `session_id`, `frame_id`, 기준 시각을 확인한다. 두 모델이 다른 프레임을 처리했다면 각 결과에 실제 프레임을 남긴다. 허용 시차·유효기간·대기·만료 정책은 [#63](https://github.com/hwayou/jonghap-project-2/issues/63)에서 정한다.

재생은 원래 표본 간 간격을 보존한다. 기록된 원천 시각을 보관하면서 재생 세션의 공통 시계로 매핑한다. 다른 실행의 호스트 단조 시각끼리는 비교하지 않는다.

## 4. 영상과 검출 좌표

`ImageFrameDTO`는 `ImageFrameRef`, `image_ref`, `pixel_format`을 가진다. `image_ref`는 원본 영상의 파일·공유 버퍼 등을 가리키는 불투명한 참조다. 예제의 `fixture://`는 가상의 참조이며 실제 영상 파일은 포함하지 않는다. `pixel_format`은 디코딩한 영상의 채널 형식이다. 예: `rgb8`, `bgr8`. 파일 압축 형식과 구분한다.

영상 좌표는 **모델 입력 영상이 아닌 원본 프레임**에 대한 0~1 정규화 좌표다.

- 원점: 좌측 상단. x: 오른쪽, y: 아래쪽.
- `x = 원본 x 좌표 / width_px`, `y = 원본 y 좌표 / height_px`.
- 박스: `x_min`, `y_min`, `x_max`, `y_max`. 폭·높이는 양수.
- 어댑터에서 crop·resize·letterbox를 역변환한 후 원본 경계로 제한한다. 원본과 겹치지 않는 후보는 제외한다. 정규화 방식·필터 설정은 `configuration_id`에 기록한다.
- RGB·Depth는 서로 다른 스트림이다. Depth를 사용한다면 RGB와의 시각·좌표 대응 및 보정 근거를 별도로 확보한다.

`detection_id`는 한 결과 레코드 안의 후보 ID다. 프레임 간 같은 물체라는 의미는 없다. 추적기가 식별한 경우만 `track_id`를 넣는다.

### 신호등 결과

`TrafficLightDetection`은 신호등 후보 박스와 검출 점수, `aspects`를 가진다. 하나의 신호등에 빨간 원형등과 초록 좌회전등이 함께 켜지는 경우처럼 복수 상태를 표현할 수 있다.

- `TrafficLightAspect.shape`: `circle`, `left_arrow`, `unknown`.
- `color`: `red`, `yellow`, `green`, `off`, `unknown`.
- 검출 점수와 등화 상태 점수는 각각 기록하며, 점수 미제공은 `null`.
- `aspects=[]`는 등화 상태를 제공하지 않았다는 뜻이다. `off`는 꺼짐을 관측한 상태이고 `unknown`은 판별 불명이다.
- 원형등이라는 사실만으로 내 차량의 직진 신호라고 확정하지 않는다. 적용 대상은 별도 선택 결과로 전달한다.

신호등 전체를 검출할지 개별 등화를 검출할지는 미정이다. 실제 모델이 개별 등화를 출력하면 어댑터의 후보 그룹화·ID 부여 규칙을 검토한다. 검출만 제공하는 모델은 색상을 임의로 채우지 않는다.

### 정지선 결과

`StopLineDetection`은 후보 ID·점수와 `bbox` 또는 `polyline`을 가진다. 둘 중 적어도 하나가 필요하다. 박스만 출력하는 모델은 `polyline=null`로 전달한다. 선을 출력한다면 원본 영상 기준 점을 두 개 이상 전달한다.

**검출 좌표와 물리적 거리는 별개의 값이다.** 박스·선 좌표를 미터로 간주하지 않는다. 거리 산출 방법과 차량 기준점·보정은 주행 추정 계약에서 확인한다.

### 실행 상태와 빈 결과

| 표현 | 의미 |
| --- | --- |
| `status=ok`, `detections=[]` | 해당 프레임을 정상 처리했으나 설정된 후처리 기준의 후보 없음 |
| `status=unavailable`, `detections=[]` | 필수 입력 없음·모델 미준비 등으로 결과 제공 불가. 사유 필수 |
| `status=error`, `detections=[]` | 실행·변환 실패. 사유 필수 |
| 결과 레코드 미도착 | 처리 중·누락 등 아직 확정하지 못한 상태. 빈 검출 결과로 대체하지 않음 |

성공한 빈 결과만으로 현실에 신호등·정지선이 없다고 확정하지 않는다. 모든 점수는 유한한 0~1 값 또는 `null`이며, 모델 사이에서 보정된 확률이나 직접 비교 가능한 값이라고 가정하지 않는다.

## 5. IMU 입력

`ImuBatchDTO`는 가속도와 자이로를 별도 목록으로 담는다. 두 스트림의 표본 수와 시각이 달라도 된다. 각 목록은 원천 관측 시각 순으로 정렬하며, 표본마다 `SampleTime`을 보존한다. 표본 한 개짜리 배치도 허용한다. 영상 프레임마다 가속도·자이로 값을 하나씩 억지로 짝짓지 않는다.

| 필드 | 단위·의미 |
| --- | --- |
| `acceleration_samples[].value` | x·y·z 가속도, **m/s²** |
| `gyroscope_samples[].value` | x·y·z 각속도, **rad/s** |
| `coordinate_frame_id` | 원천 센서·카메라·차량 등 좌표계 ID. 축 정의와 변환은 보정 기록 참조 |
| `acceleration_kind=specific_force` | 가속도계의 측정값. 정지 중에도 중력의 영향을 받으며 차량 전방 가속도와 구분 |
| `acceleration_kind=gravity_removed` | 중력 제거를 수행한 값. 처리 방법을 생산자 설정·보정 기록에 명시 |
| `issues` | 표본 누락, 시계 대응 실패 등 수집 시 확인한 원인 |

빈 목록은 해당 배치에서 표본을 제공하지 않았다는 뜻이며 0벡터와 다르다. 배치가 완전하다고 가정하지 않는다. 이미 확인된 누락은 `missing_samples`로 기록한다. 실제 표본 주기·누락 판별 방법·동기화 허용 오차는 장비와 어댑터 검증 후 확정한다.

D435i의 IMU 표본은 자체 시각을 가지며, SDK 문서는 깊이 센서 하드웨어 시계와 좌표계·보정을 설명한다. 이 사실만으로 RGB·두 모델 출력까지 동일 시각에 정렬됐다고 간주하지 않는다. [RealSense D435i 문서](https://github.com/realsenseai/librealsense/blob/master/doc/d435i.md)

IMU 측정값만으로 절대 속도가 바로 확보된다고 가정하지 않는다. 초기 조건·바이어스·중력·장착 방향·누적 오차를 다루는 주행 추정은 별도 알고리즘의 책임이다.

## 6. 방향·대상 선택과 주행 추정

`DrivingContextDTO`는 외부 방향 설정과 대상 선택 결과를 전달한다. `movement`는 `straight`, `left`, `unknown`이며, 대상 신호·정지선은 `{result_record_id, detection_id}`로 참조한다. 방향을 모르면 `unknown`, 대상을 고르지 못했으면 `null`과 사유를 전달한다. `approach_id`도 미식별이면 `null`이다. 접근 시작·종료·복구 정책은 #63에서 정한다.

`MotionEstimateDTO`는 하나의 `reference_at`을 기준으로 다음 추정값을 담는다.

| 필드 | 의미 |
| --- | --- |
| `speed_mps` | 전진 속력, m/s, 0 이상 |
| `forward_acceleration_mps2` | 차량 전방 축 가속도, m/s². 전방 가속은 양수, 감속은 음수 |
| `distance_to_stop_line_m` | 선택 정지선까지의 남은 거리, m, 0 이상. 차량 기준점은 보정 설정으로 명시 |
| `arrival_time_s` | 같은 기준 시각에서 선택 정지선에 도달할 때까지의 시간, s, 0 이상 |

각 필드는 `ScalarEstimate(value, confidence, issues)`다. 추정하지 못한 값은 `value=null`과 사유를 담는다. `0`은 실제 추정값이며 누락 표시가 아니다. 시간·위치 보정을 거쳐 동일 시각으로 맞춘 결과만 하나의 DTO로 묶는다. 거리와 도달시간이 있다면 `stop_line` 참조가 필요하다.

도달시간 예측의 향후 주행 가정·범위는 생산자 설정으로 남긴다. 정지선을 지났는지 등의 상태는 음수 거리를 임의로 넣어 표현하지 않고 후속 상태 계약에서 정한다.

## 7. 샘플과 검증

JSONL은 줄마다 `{type, payload}` 형태다. `type`은 `image_frame`, `imu_batch`, `traffic_light_result`, `stop_line_result`, `driving_context`, `motion_estimate` 중 하나다. Python의 `tuple`은 JSON 배열, `Enum`은 문자열, `None`은 `null`로 표현한다. 이 포맷은 초안 검토·재생용 표현이며 전송 방식은 별도 어댑터에서 선택한다.

모든 예제는 `origin=synthetic`이다. 검출 점수·속도·거리는 주입한 값이며 실제 장비·모델 성능을 뜻하지 않는다. 같은 프레임의 두 모델이 서로 다른 순서·시각에 완료되는 경우, 서로 다른 IMU 표본 수, IMU 누락·시계 대응 실패, 정상적인 빈 결과, 실행 실패, 추정값 누락과 유효한 0을 포함한다.

```bash
python3 -m venv /tmp/jonghap-dto-venv
/tmp/jonghap-dto-venv/bin/python -m pip install -e '.[dev]'
/tmp/jonghap-dto-venv/bin/python -m examples.input_contracts
/tmp/jonghap-dto-venv/bin/python -m pytest
/tmp/jonghap-dto-venv/bin/python -m mypy
/tmp/jonghap-dto-venv/bin/python -m ruff check src examples tests
```

타입 정의에 더해 좌표 범위·유한한 수치·누락 사유 등의 기본 불변 조건을 검사한다. JSON을 Python 타입으로 복원하는 디코더, 입력 사이의 참조 검사, 시계열 유효성 검사와 판정은 후속 어댑터·앱에서 구현한다.

## 8. 확인이 필요한 항목

| 항목 | 확인 대상·후속 작업 |
| --- | --- |
| 두 실제 모델의 입력 크기·전처리·출력·클래스, 신호등 그룹화, 정지선 기하 형식 | AI 담당과 #49 검토 |
| RGB·IMU의 실제 시각·주기·좌표계·보정, RGB/Depth 대응 | 보드 담당, #64 |
| 거리의 차량 기준점, 속도·거리·도달시간 산출 방법과 오차 | AI·보드 담당과 #49 검토 |
| 대상 신호 선택, 황색 전환·추적 ID·접근 ID 부여 | #50, #63 |
| 황색 지속시간 입력, 입력 유효기간·복구·경고·재시도 | #63 |

이 초안과 모의 입력만으로 #49를 완료 처리하지 않는다. 실제 모델·전처리와의 대응 및 실제 샘플을 확인하고, AI 담당 검토 후 계약을 확정한다. 판정·상태·알림 정책은 #63에서 정의하고 앱은 #51에서 구현한다.
