# 첫 작업 가이드

GitHub나 PR이 처음이어도 아래 순서대로 하면 됩니다. 첫 주에는 기능의 크기보다 **본인 브랜치에서 첫 PR을 올리는 것**이 더 중요합니다.

## 1. 저장소 받기

```bash
git clone <저장소-주소>
cd KoEmoKit
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
```

## 2. 작업 브랜치 만들기

최신 `main`을 받은 뒤, 역할과 작업을 알아볼 수 있는 브랜치를 만듭니다.

```bash
git switch main
git pull
git switch -c feat/<이름>-<작업>
```

예: `feat/yoonseo-ui-layout`, `docs/yeonsoo-label-guide`

## 3. 변경 저장하기

```bash
git status
git add <바꾼-파일>
git commit -m "docs: 라벨 기준 초안 추가"
git push -u origin <브랜치-이름>
```

커밋 메시지 앞에는 `feat:`, `fix:`, `docs:`, `test:` 중 알맞은 것을 붙입니다.

## 4. Pull Request 올리기

GitHub에서 **Compare & pull request**를 누르고 다음 내용을 적습니다.

- 무엇을 바꿨는지
- 직접 확인한 방법
- 아직 결정이 필요한 점

다른 팀원 1명의 확인을 받은 뒤 `main`에 병합합니다. 처음 한 번은 팀 전체가 30분 정도 함께 화면을 보며 clone → branch → commit → push → PR 과정을 진행하는 것을 권장합니다.

## 마감 규칙

- 개인 작업은 수업 최종 마감 4일 전까지 PR로 올립니다.
- 리뷰와 수정 후 최종 마감 3일 전까지 `main`에 병합합니다.
- 채점 대상이 `main`인 경우, 병합되지 않은 브랜치의 작업은 제출물로 인정되지 않을 수 있습니다.
- 수업의 공식 마감 및 수정 금지 규정이 이 문서보다 우선합니다.

