# jonghap-project-2

## 앱 코어

수집, 판정·상태 갱신, 알림 전달, 상태 출력의 네 유스케이스가 하나의 불변 주행상태 뷰모델을 사용합니다. 관측과 딜레마존 계산은 아웃바운드 포트로 연결하고, 정지·통과 결과를 경고 여부로 바꾸는 알림 정책은 내부 도메인 로직으로 둡니다.

| 위치 | 책임 |
| --- | --- |
| [설계 문서](docs/application-design.md) | 경계·유스케이스·관측과 판정 계약·미정 정책 |
| [application/ports.py](src/dilemma_zone/application/ports.py) | 네 인바운드 포트와 관측·판정·알림·출력·기록 아웃바운드 포트 |
| [application/models.py](src/dilemma_zone/application/models.py) | 앱 소유 관측·판정 계약과 불변 뷰모델 |
| [application/collection.py](src/dilemma_zone/application/collection.py) | UC-01: 관측 조회·부분 갱신. 판정 포트·알림 정책에 의존하지 않음 |
| [application/evaluation.py](src/dilemma_zone/application/evaluation.py) | UC-02: 입력 검증, 외부 판정 포트·내부 알림 정책 호출, 결과 반영 |
| [application/delivery.py](src/dilemma_zone/application/delivery.py) | UC-03·04: 알림·출력 전달과 처리 결과 기록 |
| [domain/notification.py](src/dilemma_zone/domain/notification.py) | 정지·통과 네 조합과 판단불가를 요구 알림 상태로 변환 |
| [adapters/simulation.py](src/dilemma_zone/adapters/simulation.py) | 시험 입력·시각·판정 결과 주입, 메모리 알림·출력·근거 어댑터 |
| [demo.py](src/dilemma_zone/demo.py) | 구현체 생성·주입과 네 판정 조합의 실행 예제 |

### 실행과 검증

Python 3.12 이상을 사용합니다. 앱과 unittest 실행에는 외부 패키지가 필요하지 않습니다.

```bash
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

### 현재 구현의 계약

- **수집 결과:** 조회 포트의 `None`은 새 표본이 없음을 뜻하며 이전 관측의 시각을 유지합니다. 취득 불가는 `Observation(value=None, issues=...)`로 반환합니다. 조회 예외는 실패 원인을 기록하고 해당 입력을 비웁니다.
- **입력 검증:** 세션·진행 방향·대상·시계 대응·미래 시각·유효기간·허용 시차를 확인합니다. 필수 입력이 부족하면 판정 알고리즘을 호출하지 않습니다. 시간 보정이나 외삽은 수행하지 않습니다.
- **판정 주입:** `EvaluateDilemmaZonePort`는 정지·통과 조건을 반환합니다. 앱 코어에는 정지거리 수식이나 추론 모델을 구현하지 않았습니다. 데모 알고리즘은 지정한 결과만 반환합니다.
- **버전 대응:** 관측 버전과 판정 버전을 구분합니다. 판정 중 새 관측이 들어오면 과거 결과를 최신 상태에 반영하지 않고 근거에 남깁니다. 판정 대기·만료 시 알림·출력에서 이전 판정을 유효한 결과로 사용하지 않습니다.
- **알림 전달:** 같은 접근·신호 사건·알림 상태의 성공한 전달은 주입한 반복 정책으로 제어합니다. 실패 재시도에는 같은 `delivery_key`를 사용하며, 어댑터가 이를 중복 제거에 사용합니다. 판단불가는 별도 상태로 전달하고 실제 표현은 어댑터에서 정합니다.
- **상태·기록:** 각 유스케이스는 독립적으로 호출할 수 있습니다. 뷰모델은 메모리에 보관하고, 외부 호출 동안 상태 잠금을 유지하지 않습니다. 판정·알림·출력·근거 기록의 실패를 구분합니다.

### 후속 확정 범위

[#51](https://github.com/hwayou/jonghap-project-2/issues/51)은 초기 구현 단계이며 다음 작업이 남아 있습니다.

- 실제 관측 제공자, 딜레마존 알고리즘, 소리·화면·영구 기록 어댑터 연결.
- [#63](https://github.com/hwayou/jonghap-project-2/issues/63)에서 유효기간·허용 시차·복구 한계·반복 주기·판정 매개변수와 출처 확정. 생성자에 값을 주입하며 내장 실차 기준값은 없습니다.
- 현재 빨강·초록, 황색시간 종료, 정지선 도달은 판정 구간 밖으로 처리합니다. 확인된 황색 시작 시각이 없는 최초 관측은 판단불가입니다. 이 초기 동작과 지연 결과 폐기·복구 시간 제한은 #63의 정책 확정 시 재검토합니다.
- 실제 런타임의 수집·판정 주기, 알림 폴링 또는 메시지 큐, 포트 호출 시간 제한·취소 처리 구성. 현재 포트는 동기식이며 실행 예제는 순서대로 호출합니다.
- [#80](https://github.com/hwayou/jonghap-project-2/pull/80)의 원천 DTO와 앱 소유 관측 계약 사이의 변환 어댑터 검토. 현재 구현은 미병합 DTO 코드에 의존하지 않습니다.
- 실제 판정 어댑터를 연결한 DZ-AT-01~11 검증과 인식·추정·실차 성능 평가. 현재 시험은 synthetic 입력과 주입한 알고리즘 결과로 앱의 동작을 검증합니다.
