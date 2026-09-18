# GitHub 설정

저장소 설정과 그 근거를 정리합니다.

## 저장소 설정

| 항목 | 설정안 | 근거 |
| --- | --- | --- |
| 공개 범위 | Private | 비공개 팀 프로젝트 |
| 기본 브랜치 | `develop` | 일반 작업의 통합과 Issue 완료 기준 |
| Merge commit | 허용 | 모든 커밋 이력 보존 |
| Squash merge | 비허용 | 모든 커밋 이력 보존 |
| Rebase merge | 비허용 | 모든 커밋 이력 보존 |
| 병합 후 브랜치 자동 삭제 | 비활성화 | 릴리스·긴급 수정의 역병합이 끝나기 전 삭제 방지 |
| Auto merge | 비활성화 | 담당자가 승인·검증 결과를 확인한 뒤 병합 |
| Issue | 활성화 | 작업과 버그 추적 |
| Wiki | 비활성화 | 협업 문서를 저장소 Markdown으로 일원화 |

## 브랜치 보호

`main`과 `develop`에 동일하게 적용합니다.

| 항목 | 설정안 | 근거 |
| --- | --- | --- |
| PR을 통한 변경 | 필수 | 작업 맥락 공유 및 변경사항 추적 |
| 동료 승인 | 작성자 외 최소 한 명 | 작업 맥락 공유 및 변경사항 추적 |
| 기존 승인 무효화 | 새 변경 시 활성화 | 추가된 변경도 리뷰 대상에 포함 |
| 리뷰 대화 해결 | 필수 | 검토 의견이 남은 상태에서 병합 방지 |
| 관리자 적용 | 활성화 | 모든 팀원에게 같은 규칙 적용 |
| Force push·브랜치 삭제 | 금지 | 공유 커밋 이력과 주요 브랜치 보존 |
| 필수 CI 검사 | CI 도입 후 지정 | 검증에 실패한 변경의 병합 방지 |
| Linear history 강제 | 비활성화 | Merge commit 허용 |

## 근거 문서

- [GitHub 브랜치 보호 기능과 지원 플랜](https://docs.github.com/en/repositories/configuring-branches-and-merges-in-your-repository/managing-protected-branches/about-protected-branches)
