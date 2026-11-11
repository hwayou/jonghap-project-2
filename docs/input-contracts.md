# 입력 DTO 계약 초안 (#49)

- 상태: **검토용 초안**, `0.1-draft`
- 관련 이슈: [#49 초기 모델·재생 입력·예측 출력 계약 확정](https://github.com/hwayou/jonghap-project-2/issues/49)
- 요구사항: [PRD 002](https://github.com/hwayou/jonghap-project-2/discussions/47)
- Python 구현: [dto.py](../src/dilemma_zone/dto.py). 표준 라이브러리의 불변 `dataclass`·`Enum`을 사용하며 목록은 `tuple`로 표현한다.

구현 검증: 저장소 루트에서 `PYTHONPATH=src python3 -B -m unittest discover -s tests -v`를 실행한다.

신호등 검출 모델, 정지선 검출 모델, 카메라의 IMU가 앱에 제공할 데이터의 형식과 의미를 제안한다. 실제 모델의 출력·전처리와 대조해 확정할 초안이다.

## 1. DTO 구성

| DTO | 전달할 데이터 |
| --- | --- |
| `ImageFrameDTO` | 원본 영상의 참조, 프레임 ID·크기·촬영 시각 |
| `ImuBatchDTO` | 시각을 가진 가속도·자이로 표본 목록 |
| `TrafficLightResultDTO` | 한 프레임에서 검출한 신호등 후보와 등화 상태 |
| `StopLineResultDTO` | 한 프레임에서 검출한 정지선 후보의 영상 좌표 |
| `DrivingContextDTO` | 진행 방향과 내 차량에 적용되는 신호등·정지선 선택 결과 |
| `MotionEstimateDTO` | 같은 기준 시각의 속도·가속도·거리·도달시간 추정값 |

두 검출 모델은 각자의 결과를 전달한다. IMU는 별도 입력으로 제공하고, 주행 추정 알고리즘이나 추후 융합 모델에서 활용한다. 추정 방법은 생산자 설정으로 식별한다.

## 2. 공통 메타데이터·시각

각 DTO의 `RecordMeta`에 아래 정보를 둔다.

| 필드 | 타입·의미 |
| --- | --- |
| `schema_version` | 문자열. 현재 `0.1-draft` |
| `session_id` | 문자열. 수집·재생 실행 ID |
| `record_id` | 문자열. 세션 안에서 유일한 레코드 ID |
| `producer` | 생산자 ID, `origin`, 버전, 설정 ID, 보정 ID |
| `published_at` | 어댑터가 레코드를 발행한 시각 |

`producer.origin`은 `live`(실제 입력), `replay`(기록 재생), `synthetic`(시험값 주입)으로 구분한다. 버전·설정·보정이 미확정이면 `null`을 사용한다. 설정 기록에는 모델 아티팩트와 전처리·후처리, 보정 적용 방법을 연결한다.

`TimePoint = {clock_id: string, ns: integer}`로 시각을 표현한다. `ns`는 0 이상의 나노초이며 **같은 `clock_id`의 시각끼리만 직접 비교**한다. 시계 ID는 장치·호스트와 실행 세션을 구분한다.

영상·IMU 표본의 `SampleTime`은 다음과 같다.

| 필드 | 타입·의미 |
| --- | --- |
| `source_at` | `TimePoint`. SDK·파일의 원천 관측 시각 |
| `received_at` | `TimePoint`. 수집 어댑터가 입력을 받은 호스트 시각 |
| `aligned_at` | `TimePoint` 또는 `null`. 공통 시계로 변환한 관측 시각 |

공통 시계 대응을 확보하지 못하면 `aligned_at=null`로 전달한다. 수신 시각을 관측 시각으로 대신하지 않는다. 재생에서도 원천 표본 간 간격을 보존한다.

## 3. 영상·검출 결과

`ImageFrameDTO`는 `meta: RecordMeta`, `frame: ImageFrameRef`, `image_ref: string`, `pixel_format: string`을 가진다. `image_ref`는 원본 파일·버퍼의 참조이고 `pixel_format`은 디코딩한 영상의 채널 형식이다. 예: `rgb8`, `bgr8`.

`ImageFrameRef`에는 `frame_id`, `camera_id`, `stream_name`, `width_px`, `height_px`, `time: SampleTime`을 둔다. 프레임 ID는 세션 안에서 유일하다.

두 모델의 결과는 다음 공통 구조를 사용한다.

| 필드 | 타입·의미 |
| --- | --- |
| `meta.record` | `RecordMeta`. 해당 모델 결과의 출처·발행 시각 |
| `meta.frame` | `ImageFrameRef`. 실제 처리한 원본 프레임 |
| `meta.source_record_ids` | 문자열 목록. 사용한 영상·IMU 등 입력 레코드 ID |
| `meta.status` | `ok`, `unavailable`, `error` |
| `meta.issues` | `{code, detail}` 목록. 결과 제공 불가·실패 등의 사유 |
| `detections` | 해당 모델의 검출 후보 목록 |

같은 프레임을 처리한 두 모델의 완료 시각은 달라도 된다. 수신 순서 대신 세션·프레임 ID와 관측 시각으로 연결한다. 두 모델이 서로 다른 프레임을 처리했다면 각각 실제 프레임을 기록한다.

| 결과 | 의미 |
| --- | --- |
| `ok`와 빈 후보 목록 | 정상 처리했지만 후처리 기준을 통과한 후보 없음 |
| `unavailable`와 빈 후보 목록 | 입력 없음·모델 미준비 등으로 결과 제공 불가. 사유 필수 |
| `error`와 빈 후보 목록 | 모델 실행·출력 변환 실패. 사유 필수 |
| 결과 미도착 | 처리 중·누락 등 아직 확정하지 못한 상태 |

검출 좌표는 **원본 프레임 기준 0~1 정규화 좌표**다. 원점은 좌측 상단이며 x는 오른쪽, y는 아래쪽이다. 어댑터에서 crop·resize·letterbox를 역변환한다. 박스는 `{x_min, y_min, x_max, y_max}`이고 폭·높이는 양수다.

### 신호등 후보

| 필드 | 타입·의미 |
| --- | --- |
| `detection_id` | 문자열. 해당 결과 안의 후보 ID |
| `bbox` | 원본 프레임의 정규화 박스 |
| `confidence` | 0~1 점수 또는 `null`. 검출 점수 |
| `aspects` | `{shape, color, confidence}` 목록. 복수 등화 상태 표현 |
| `track_id` | 문자열 또는 `null`. 추적기가 제공한 경우에만 기록 |

`shape`는 `circle`, `left_arrow`, `unknown`이다. `color`는 `red`, `yellow`, `green`, `off`, `unknown`이다. 빨간 원형등과 초록 좌회전등이 함께 켜지는 상태도 표현한다. `aspects=[]`는 등화 상태 미제공, `off`는 꺼짐 관측, `unknown`은 판별 불명이다.

신호등 후보라는 사실과 내 차량에 적용되는 신호라는 판단을 구분한다. 점수의 의미는 모델별로 확인하며 직접 비교 가능한 확률로 가정하지 않는다.

### 정지선 후보

`detection_id`, `confidence`, `track_id`와 함께 `bbox` 또는 `polyline`을 전달한다. 둘 중 적어도 하나가 필요하다. `polyline`은 원본 프레임 기준 정규화 점 `{x, y}` 두 개 이상의 목록이다. 박스만 제공하는 모델은 `polyline=null`로 전달한다.

정지선의 **영상 좌표와 미터 단위 거리는 별개**다. 거리 산출에는 보정·추정 방법과 차량 기준점이 필요하다.

## 4. IMU 입력

| 필드 | 타입·의미 |
| --- | --- |
| `meta` | `RecordMeta` |
| `imu_id` | 문자열. 센서 식별자 |
| `coordinate_frame_id` | 문자열. 축 정의·변환을 보정 기록과 연결하는 좌표계 ID |
| `acceleration_kind` | `specific_force` 또는 `gravity_removed` |
| `acceleration_samples` | `{time: SampleTime, value: {x, y, z}}` 목록. 단위 **m/s²** |
| `gyroscope_samples` | 같은 구조의 표본 목록. 단위 **rad/s** |
| `issues` | `{code, detail}` 목록. 표본 누락·시계 대응 실패 등의 사유 |

가속도와 자이로의 표본 수·시각은 달라도 된다. 각 목록은 원천 관측 시각 순으로 전달하며, 영상 프레임마다 값을 하나씩 맞추지 않는다. 빈 목록은 표본 미제공이며 0벡터와 구분한다.

`specific_force`는 중력의 영향을 받는 가속도계 측정값이다. `gravity_removed`는 중력 제거를 수행한 값으로 처리 방법을 설정에 명시한다. IMU 원천 좌표와 차량 전방 축은 보정으로 대응해야 한다. IMU 표본 자체를 절대 속도로 취급하지 않는다.

## 5. 방향·대상과 추정값

`DrivingContextDTO`에는 `meta`, `reference_at`, `approach_id`, `movement`, `traffic_light`, `stop_line`, `issues`를 둔다. `movement`는 `straight`, `left`, `unknown`이다. 선택한 대상은 `{result_record_id, detection_id}`로 참조하며, 미식별 대상·접근은 `null`과 사유로 표현한다. 참조는 같은 세션 안에서 해석한다.

`MotionEstimateDTO`에는 `meta`, `reference_at`, `source_record_ids`, 선택 정지선 참조 `stop_line`과 아래 추정값을 둔다.

| 필드 | 단위·의미 |
| --- | --- |
| `speed_mps` | m/s, 0 이상 전진 속력 |
| `forward_acceleration_mps2` | m/s², 차량 전방 가속은 양수·감속은 음수 |
| `distance_to_stop_line_m` | m, 선택 정지선까지 남은 거리 |
| `arrival_time_s` | s, 기준 시각부터 선택 정지선까지의 예상 도달시간 |

추정값은 각각 `{value, confidence, issues}`로 표현한다. 미추정은 `value=null`과 사유, 실제 0은 `value=0`으로 구분한다. 수치는 유한해야 하며 거리·도달시간은 0 이상이다. 거리·도달시간을 제공하면 선택 정지선 참조와 차량 기준점·예측 가정을 명시해야 한다. 모든 값은 같은 `reference_at`을 기준으로 맞춘다.

## 6. 미추정 필드의 예

아래는 `MotionEstimateDTO` 안의 추정값 표현 예이며 합성 시험값이다.

```json
{
  "speed_mps": {"value": 0.0, "confidence": null, "issues": []},
  "distance_to_stop_line_m": {
    "value": null,
    "confidence": null,
    "issues": [{"code": "not_estimated", "detail": "거리 추정 결과 없음"}]
  }
}
```

## 7. 검토할 항목

- 두 모델의 실제 입력·출력·클래스, 신호등 전체·개별 등화 검출 여부, 정지선의 박스·선·분할 출력 형식.
- 입력 크기·채널·정규화·좌표 역변환, IMU 융합 여부와 전처리 설정.
- 실제 영상·IMU의 시계·주기·좌표·보정·누락과 RGB/Depth 대응.
- 속도·거리·도달시간의 생산자, 차량 기준점, 예측 가정과 실제 샘플.

위 항목은 AI·보드 담당자와 #49에서 검토한다. 허용 시차·유효기간, 대상 선택·황색 전환, 재판정·복구·알림 정책은 #50·#63에서 구체화한다. 앱 구현은 #51에서 진행한다.
