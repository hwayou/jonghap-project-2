# TDA4VM 추론 최적화 실험 자료

[이슈 #88](https://github.com/hwayou/jonghap-project-2/issues/88)에 인용한 보드 측정값이다. 아래 CSV는 발표용 표와 그래프를 다시 만들 수 있도록 완료된 실행에서 추출했다. 시간 단위는 ms다.

| 조건 | 평균 배치 지연 | 수신→게시 P95 | 모델별 처리량 | 영상·반복 |
| --- | ---: | ---: | ---: | --- |
| 최적화 전 | 592.5 ms | 697.6 ms | 3.25 FPS | 519프레임 × 4회 |
| 최적화 후 | 81.02 ms | 143.3 ms | 10.53 FPS | 519프레임 × 1회 |
| 팀 보고서 방식 재현 | 85.35 ms | 151.8 ms | 10.00 FPS | 519프레임 × 1회 |
| 최종 코드 확인 | 82.19 ms | — | — | 64프레임 × 1회, 모델별 성공 26건 |

**측정 환경.** TI SK-TDA4VM, Arago 2025.01, Python 3.12.9, TI ONNX Runtime 1.15.0, OpenCV 4.9.0. `fixtures/video/sample01.mp4`(1920×1080, 30 FPS)를 비동기 재생했다. 신호등·정지선은 TIDL로 동시에 실행하고 속도 모델·IMU·화면은 끄고 JSONL 기록은 켰다. 최종 조합은 배치 1개, 두 TIDL 세션의 내부 스레드 각 1개다. 모델 검출 정확도와 실카메라부터 최종 판단까지의 지연은 별도 평가 대상이다.

## 통합 전후와 설정별 비교

- [프레임별 측정값](batch-samples.csv)의 `batch_ms`는 입력 확보부터 두 모델 결과의 상태 게시까지다. **실행마다 첫 배치(`batch=1`)를 제외**하고 평균을 구한다. 초기 원본은 4회의 남은 표본을 합산했다. 최종 코드 확인은 26배치 중 25개의 평균이다.
- [실행별 통계](app-runs.csv)의 `receive_to_publish_p95_ms`는 디코딩 직후 수신부터 상태 게시까지의 실행별 95백분위(선형 보간)다. 첫 배치도 포함한다. FPS는 모델별 성공 프레임 수 ÷ 실행 시간이다. 반복 실행의 대표 P95와 FPS는 실행별 값의 중앙값이다.
- `condition`은 초기 원본(`original`), 전체 적용(`all_optimizations`), 팀 보고서 재현(`team_reproduction`), 최종 코드 확인(`deployed`)을 구분한다. `batches_2/1`은 동시 배치 수, `ort_2/1`은 TIDL의 ORT 내부 스레드 수만 바꾼 독립 실험으로 조건별 4회다. `run`은 해당 실험 내 실행 번호이며, 빈 배치 평균 칸은 이슈에 사용하지 않은 값이다.

## 최적화 항목별 비교

[단계별 측정 표본](stage-samples.csv)에서 `metric`과 `variant`로 묶은 `wall_ms`의 중앙값을 사용한다. `frame`은 원본 영상의 1부터 시작하는 순번이고 `repeat`은 예열 후 측정 회차다.

| metric | 측정 범위 | before → after | 조건별 표본 |
| --- | --- | ---: | ---: |
| `rgb_frame` | 디코딩된 영상에서 RGB 프레임 생성 | 4.78 → 2.63 ms | 16프레임 × 5회 |
| `traffic_pre` | 신호등 PIL 중간 경로 → OpenCV 전처리 전체 | 33.34 → 3.09 ms | 8프레임 × 5회 |
| `stopline_resize` | 정지선 ROI 축소 | 14.79 → 6.96 ms | 8프레임 × 5회 |
| `normalize` | 동일 픽셀 산술 정규화 → Direct LUT 및 텐서 재사용 | 10.07 → 2.19 ms | 8프레임 × 5회 |
| `class_select` | 유한값 검사와 픽셀별 클래스 선택 | 12.73 → 6.03 ms | 16프레임 × 5회 |
| `mask_restore` | 클래스 마스크를 원본 좌표로 복원 | 2.58 → 0.75 ms | 16프레임 × 5회 |

단계별 표본은 독립 실험에서 왔고 두 모델은 병렬로 실행됐다. 통합 효과에는 위의 통합 실행값을 사용한다. 보드 재부팅으로 중단된 실행과 예열은 단계별 표본에서 제외했다. 공개된 최초 보드 점검에서는 속도 모델도 켰으므로 당시 CPU 사용률과 프레임 수는 별도 조건이다. [초기 보드 점검 #85](https://github.com/hwayou/jonghap-project-2/issues/85#issuecomment-7192708702)

## 작업별 데이터 찾아보기

| 작업 | 결과와 표본 | 수치 해석 조건 |
| --- | --- | --- |
| RGB·정지선·신호등 전처리 최적화 | 위의 [실행 통계](app-runs.csv), [배치 지연](batch-samples.csv), [단계 표본](stage-samples.csv) | 1920×1080, 신호등·정지선 TIDL. 최고 처리량과 실차 검출 정확도는 별도 지표다. |
| 모델 입력 ROI와 HUD | [실제 영상의 두 ROI](hud/roi-preview.png), [이전 검출을 표시한 장면](hud/held-preview.png), [전처리 동등성 테스트](../../../tests/test_stopline_normalization.py) | 별도 실행에서 얻은 데스크톱 화면. ROI 범위를 줄이면 검출 대상도 달라진다. |
| RealSense·KMS 출력 | [카메라 포맷 및 깊이 정렬 검증](../../../tests/test_realsense_camera.py), [보드 구동 설정](../../../configs/board.toml) | 카메라 입력 변환은 모의 SDK 테스트, 가속도 스트림은 아래 실물 측정으로 확인했다. |
| 교대 실행 | [조건별 CPU·C7x·호출 수](alternating-load.csv), [측정 방법](alternating-load.md) | 519프레임, 네 조건 각각 한 번 완주. |
| 입력 한 배치 선행 준비 | [4회 실행 요약](input-lookahead-board-runs.csv), [1,038개 배치 시각](input-lookahead-board-batches.csv), [실험 방법](input-lookahead.md) | 1440×810·15 Hz·260프레임, 기준–선행–선행–기준 순서. |
| FlexiNet 시간 합성곱의 TIDL용 변환 | [동일 입력의 원본·변환 출력 20쌍](temporal-speed/windows.csv), [재현 코드](temporal-speed/compare.py) | sample09–12의 13프레임 구간에서 CPU FP32로 비교. 최대 절대 차이 0.000075 m/s 미만. 차량 속도 정답과의 오차는 측정하지 않았다. |
| **신호등 HMM과 황색 사건 추적** | [보드의 추론 210회](signal-hmm/sample01-board.csv), [별도 실행의 원시 검출 259회](signal-hmm/roi-baseline.jsonl), [정상·노이즈 주입 재생 결과](signal-hmm/replay.csv), [재현 코드](signal-hmm/replay.py) | 재현에는 `06d2db2`의 HMM 구현을 사용한다. 보드 CSV는 260프레임 중 처리된 210건이다. 황색으로 판정된 32건의 사건 ID와 시작 시각이 같았다. 재생 실험은 같은 입력을 두 번 사용하고 두 번째 실행에서만 145번 프레임의 황색 검출을 녹색 0.99로 바꿨다. 두 실행의 프레임 수와 분모를 구분한다. |
| **영상 속도 + IMU 적분** | [D435i 실물 가속도·CPU/TIDL 기준값 지연](visual-imu/board-summary.csv) | 커널 6.12.17-ti-00773-gcdcaeac783e3-dirty, 동일 D435i. 당시 사다리꼴 적분판의 실행 종료 출력에서 옮긴 값이다. CPU·TIDL 각각 영상 기준값 1회. 개별 IMU 원시 표본과 실차 속도 정답은 포함하지 않는다. |
| **속도·가속도 칼만 필터** | [합성 입력과 22개 계산 단계](speed-kalman/synthetic.csv), [재현 코드](speed-kalman/synthetic.py), [어댑터 통합 테스트](../../../tests/test_visual_imu_speed.py) | 지연된 영상 관측 10→14 m/s 및 일정 가속도 2 m/s²를 사용하는 결정적 예제. 실물 IMU 적분판의 보드 측정과 구분한다. |
| 황색 첫 판정 유지·교차로 통과·속도 시차 | [판정 회귀 테스트](../../../tests/test_application.py), [HUD 테스트](../../../tests/test_hud_view.py), [재생·추적 테스트](../../../tests/test_replay_approach.py) | 합성 시계로 정지·미검출·재검출·시차 경계와 만료 동작을 검증한다. |

HMM 재생에는 당시 [06d2db2 코드](https://github.com/hwayou/jonghap-project-2/tree/06d2db2)와 그 커밋에 포함된 스크립트를 함께 사용한다. 나머지 재현 코드는 저장소 루트에서 `PYTHONPATH=src python3 <스크립트 경로>`로 실행한다. CSV는 표준 출력으로 기록된다. 황색 보드 CSV의 `first_yellow_ns`와 `uncertainty_ns`는 영상 기준 나노초이고, `observation_frame`은 실제로 사용한 관측이다. 칼만 CSV의 `speed_variance_m2_s2`는 필터가 추정한 속도 분산이다. IMU 표의 `fused_outputs`는 한 번 이상 관측한 서로 다른 융합 출력 수이며 TIDL 실험은 20건에서 종료했다.
