# 딜레마존 판정 시스템의 구조

[처음으로](../../README.md) · [설계 결정](hexagonal-architecture.md) · [초기 설계 기록](application-design.md) · [편집용 도면](driving-system.drawio)

![카메라와 영상에서 신호와 거리, 속도를 얻어 판정과 HUD로 전달하는 과정](../images/architecture.svg)

## 한 프레임을 처리하는 과정

1. **시작과 조립** — [실행 스크립트](../../run)가 설정을 선택한다. [진입점](../../src/dilemma_zone/headless.py)은 [어댑터 팩터리](../../src/dilemma_zone/adapter_factory.py)와 [애플리케이션 조립 코드](../../src/dilemma_zone/bootstrap.py)를 호출한다. 포트가 입력과 결과의 형식을 정하므로 같은 판정 코드를 PC와 보드에서 사용한다.
2. **입력 수집** — [주행 런타임](../../src/dilemma_zone/adapters/inbound/runtime/driving.py)이 카메라 프레임과 속도 관측을 수집한다. 동기 파일 재생에서는 영상의 시각을 사용한다. PC의 속도 모델은 영상 13장의 중앙 시점, 보드의 IMU 적분기는 가속도 표본 시점을 기준으로 한다.
3. **신호와 노면 인식** — [신호 추적기](../../src/dilemma_zone/adapters/outbound/model_inference/traffic/_target.py)는 직진 대상 신호의 상자와 황색 시작 시각을 추적한다. [정지선 처리](../../src/dilemma_zone/adapters/outbound/model_inference/stopline/_replay.py)는 노면을 평면으로 가정해 거리를 추정한다. [거리 필터](../../src/dilemma_zone/adapters/outbound/model_inference/stopline/_distance_filter.py)는 검출과 이동량을 반영한다.
4. **검증과 판정** — [판정 서비스](../../src/dilemma_zone/application/use_cases/decide_dilemma_zone.py)가 대상, 시각, 관측 유효성을 확인한다. 필수 입력이 부족하면 판단을 보류한다. 황색 판정 대상이 아니면 `out_of_scope`로 구분한다.
5. **표시와 기록** — [알림 정책](../../src/dilemma_zone/domain/notification_policy.py)이 판정을 알림 의도로 바꾼다. 기본 구성은 외부 알림 장치 전송을 생략한다. [HUD](../../src/dilemma_zone/adapters/outbound/view/hud.py)는 공유 상태를 읽고 보드의 [주행 로거](../../src/dilemma_zone/adapters/outbound/evidence/drive_log.py)는 실행 근거를 저장한다.

## 정지와 통과의 계산

[운동학 계산기](../../src/dilemma_zone/adapters/outbound/dilemma_zone_conditions/kinematic.py)는 차량 속도 **v**(m/s), 정지선까지의 거리 **d**(m), 남은 황색 시간 **T**(s)를 사용한다. 아래는 현재 설정의 실험용 가정이다. 반응 시간은 1초, 거리 여유는 1 m, 시간 여유는 0.2초, [기준 감속도](../../src/dilemma_zone/adapters/outbound/deceleration/fixed.py)는 3.048 m/s²다.

| 확인할 조건 | 계산 |
| --- | --- |
| 정지선 앞에서 멈출 수 있는가 | 반응 거리와 제동 거리, 여유 거리의 합이 남은 거리 이하다. `v × 1.0 + v² / (2 × 3.048) + 1.0 ≤ d` |
| 황색이 끝나기 전에 정지선에 도달하는가 | 현재 속도를 유지한 도달 시간에 여유를 더한 값이 남은 황색 시간보다 짧다. `d / v + 0.2 < T` |

통과 조건은 **정지선 도달**을 기준으로 한다. 교차로 전체를 빠져나가는 시간은 계산하지 않는다. 기본 황색 지속시간은 3초로 가정한다. 실제 신호 주기, 도로 경사와 노면 마찰은 별도로 측정하지 않는다.

예를 들어 속도가 10 m/s이고 남은 황색 시간이 2초라면 정지에 필요한 거리는 약 27.4 m다. 정지선이 22 m 앞에 있으면 정지 여유가 부족하고, 통과에도 여유를 포함해 2.4초가 걸린다. 이 경우 두 조건이 모두 성립하지 않아 `NEITHER`로 분류한다.

[판정 규칙](../../src/dilemma_zone/domain/values.py)은 통과가 가능하면 `GO`, 정지만 가능하면 `STOP`, 둘 다 불가능하면 `NEITHER`를 선택한다. 계산에 필요한 관측이 없거나 유효하지 않으면 `undetermined`로 처리한다.

## 구현 경계와 과거 실험

- [애플리케이션 포트](../../src/dilemma_zone/application/ports/)는 DTO와 호출 계약을, [유스케이스](../../src/dilemma_zone/application/use_cases/)는 수집·추론·판정·알림·출력 순서를 담당한다.
- 보드와 PC의 차이는 [어댑터](../../src/dilemma_zone/adapters/outbound/)와 [설정](../../configs/)에 둔다. 모의 장치로 같은 경계를 검증하는 예는 [테스트](../../tests/test_bootstrap.py)에서 볼 수 있다.
- [실험 기록](../evaluation/inference-optimization/README.md)에는 HMM과 영상 속도·IMU 융합 등의 비교도 포함한다. 보드 기본 설정은 검출 색을 추적하고 IMU로 속도를 추정한다.
- 편집용 도면은 클래스, 시스템, 시퀀스 세 페이지로 구성된다. 초기 제안명과 현재 코드의 이름이 다른 부분은 위 모듈 링크를 기준으로 확인한다.
