# KoEmoKit

한국어 문장의 감정을 분류하고, 여러 오픈소스 모델의 성능을 비교하며, 결과를 직접 검토할 수 있는 도구를 만드는 4인 팀 오픈소스 SW 텀프로젝트입니다.

## 목표

- 한국어 감정 분류 모델 2~3개를 같은 조건에서 비교합니다.
- CSV 입력과 예측 결과 저장을 지원하는 패키지/CLI를 만듭니다.
- Streamlit 기반 웹 UI에서 문장 입력, 결과 확인, 간단한 시각화를 제공합니다.
- 6개 감정 라벨의 기준과 평가 절차를 문서화합니다.

> 감정 라벨과 데이터셋은 팀 합의 및 이용약관 확인 후 확정합니다. AI Hub 원본 데이터는 이 저장소에 올리지 않습니다.

## 기본 구조

```text
KoEmoKit/
├─ app/                 # Streamlit UI
├─ data/examples/       # 직접 작성한 공개 예제만 저장
├─ docs/                # 역할, 라벨링, Git/PR 가이드
├─ src/koemokit/        # 패키지 코드
├─ tests/               # 자동 테스트
├─ LICENSE-TODO.md      # 라이선스 선택 전 검토 사항
└─ pyproject.toml
```

## 빠른 시작

Python 3.10 이상을 권장합니다.

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
pytest
```

웹 화면은 다음 명령으로 실행합니다.

```bash
streamlit run app/streamlit_app.py
```

## 팀 작업 원칙

1. `main`에 직접 커밋하지 않고, 작업별 브랜치를 만듭니다.
2. 작게라도 매주 본인 계정으로 커밋과 PR을 남깁니다.
3. PR은 다른 팀원 1명이 확인한 뒤 병합합니다.
4. 수업 최종 마감보다 3일 앞선 내부 마감까지 `main` 병합을 완료합니다.
5. 외부 데이터와 모델은 출처, 라이선스, 재배포 가능 여부를 확인합니다.

처음 참여하는 팀원은 [초기 작업 가이드](docs/getting_started.md)와 [역할별 작업 계획](docs/team_work_guide.md)을 먼저 읽어 주세요.

## 개발용 예측 API

```python
from koemokit import predict, predict_batch

result = predict("오늘 할 일을 끝냈다.")
results = predict_batch(["첫 문장", "두 번째 문장"])
```

현재 기본값은 모델 없이 실행되는 mock입니다. 결과에는 `is_mock=True`, `model_id="mock-v1"`, `confidence=None`이 표시됩니다. 같은 입력은 같은 임시 라벨을 반환하며 성능 평가에는 사용하지 않습니다.

[API와 입력·오류 규칙](docs/api.md) · [기존 Aigent 모델과 비교 후보 검토](docs/model_review.md)

## 데이터 주의사항

- `data/examples/`에는 팀이 직접 작성했거나 재배포가 명확히 허용된 소량의 예제만 둡니다.
- AI Hub 등 별도 약관이 있는 데이터의 원본, 가공본, 인증정보는 커밋하지 않습니다.
- 정식 평가 데이터의 출처와 분리 방법은 팀 합의 후 문서화합니다.

## 라이선스

아직 선택하지 않았습니다. 공개 범위와 의존 모델/데이터의 조건을 검토한 뒤 결정합니다. 자세한 내용은 [LICENSE-TODO.md](LICENSE-TODO.md)를 참고하세요.

