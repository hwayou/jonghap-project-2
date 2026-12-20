# 주행 기록과 독립 관찰 표식

[보드 준비](board.md) · [실차 주행 집계](../evaluation/road-tests/README.md) · [기록 코드](../../src/dilemma_zone/adapters/outbound/evidence/drive_log.py)

이 프로젝트는 연구용 시제품이다. 판정 결과를 실제 운전 판단에 사용하지 않는다. 조작과 표식 입력은 동승자가 맡는다.

## 시작과 종료

[정차 점검](board.md)을 마치고 차량이 멈춰 있는 상태에서 시작한다. 초기 속도를 0으로 두고 가속도 편향을 보정한다.

```bash
./run
./run status
```

`READY`와 실행 폴더를 확인한다. 기본 설정에서 서비스는 SSH 연결이 끊겨도 동작한다. 동승자는 별도 터미널에서 `./run passenger`를 실행하고 실제 출발은 `d`, 완전 정차는 `s`, 황색 전환은 `y`로 기록한다. `q`는 표식 도구만 닫는다.

별도 계기에서 관측한 속도는 예를 들어 `./run mark speed 30 --source speedometer`로 남긴다. 단위는 km/h이고 출처는 `speedometer`, `obd`, `gnss` 중 실제 관측에 맞춰 선택한다. 수동 표식의 시각은 보드에서 입력을 받은 시점이다.

```bash
./run stop
./run report output/drives/실행폴더명
```

마지막 명령의 경로를 `READY`에 표시된 실제 폴더로 바꾼다. 종료 상태와 누락 건수를 확인한다. 비정상 종료 시 보고서는 마지막 체크포인트에서 디스크 기록이 확인된 범위만 읽는다.

## 저장 범위

[보드 설정](../../configs/board.toml)의 `[logging]`에서 기록을 제어한다.

| 설정 | 의미 |
| --- | --- |
| `enabled = true` | `output/drives/` 아래에 실행별 폴더와 표식 기능을 만든다. 끄면 파일과 표식을 남기지 않는다. |
| `road_test = true` | 실카메라 기본 실행을 실차 시험으로 분류한다. 파일 재생은 `replay`로 분류한다. |
| `full_imu = false` | 첫 실차 주행에는 전체 IMU, 이후에는 사건 구간을 기록한다. 매번 전체를 저장하려면 `true`로 바꾼다. |

`run.json`에 실행 상태, 호스트, 코드·모델 해시와 파일별 기록 범위가 담긴다. 원본은 Git에서 제외한다. 공유할 때에는 식별 정보와 표식을 검토하고 필요한 집계만 추출한다.
