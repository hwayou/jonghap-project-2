# 개발과 검증

기준 브랜치는 `main`이다. [v1](https://github.com/hwayou/jonghap-project-2/releases/tag/v1)에는 당시 보드 배포본과 설정이 보존되어 있다.

## 변경 절차

1. 최신 `main`에서 작업 브랜치를 만든다. 예를 들어 `git switch -c docs/board-guide origin/main`을 사용한다.
2. 실행 환경을 바꿀 때는 [PC용 설정](configs/desktop.toml)과 [보드용 설정](configs/board.toml)을 구분한다. 개인 설정은 `configs/*.local.toml`에 둔다.
3. 변경과 관련된 테스트를 추가하고 아래 검증을 실행한다.
4. `main`을 대상으로 PR을 열어 목적, 확인한 환경, 결과와 미검증 항목을 적는다. 관련 이슈가 있으면 연결한다.

## 테스트

[PC 환경](docs/guides/desktop.md)을 준비한 뒤 저장소 루트에서 실행한다.

```bash
source .venv/bin/activate
python -m unittest discover -s tests
./run demo --no-window --frames 3
git diff --check
```

[GitHub Actions](.github/workflows/test.yml)도 Linux와 Python 3.12에서 테스트를 실행한다. 녹화 영상의 CPU 추론과 모의 장치 테스트를 포함한다. RealSense, KMS 또는 TIDL을 변경했다면 [보드 점검](docs/guides/board.md) 결과를 별도로 남긴다.

## 자료 관리

- 실행 로그와 장치별 설정, 인증 정보는 커밋에서 제외한다. 영상과 모델을 추가할 때는 출처와 배포 범위를 확인한다.
- 측정 자료는 `docs/evaluation/`에 둔다. 하드웨어, 입력, 실행 횟수, 측정 구간과 집계 방식을 명시한다.
- 판정 로직을 바꿀 때는 [설계 문서](docs/architecture/overview.md)의 조건과 경계값을 함께 검토한다.
