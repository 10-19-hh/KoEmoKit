# KoEmoKit

한국어 대화의 감정을 분류하고, 결과를 검토하며, 같은 조건에서 모델을 평가할 수 있는 패키지·CLI·웹 UI를 만드는 4인 팀 오픈소스 SW 텀프로젝트입니다.

## 목표

- 기존 `edgar1019/aigent-emotion-taxonomy-v2`를 기본 모델로 연결합니다.
- CSV 입력과 예측 결과 저장을 지원하는 패키지/CLI를 만듭니다.
- Streamlit 기반 웹 UI에서 대화 입력, 결과 확인, 검토 대상 선별과 오류 분석을 지원합니다.
- 6개 감정 라벨의 기준과 평가 절차를 문서화합니다.
- 기본 모델을 독립 시험 데이터로 평가한 뒤, 동일 라벨·동일 입력·동일 시험 데이터로 비교 가능한 후보를 벤치마크에 추가합니다.

> 감정 라벨은 분노·기쁨·불안·당황·슬픔·무기력(`remind-coarse-v2`)을 유지합니다. MVP는 HS01·HS02와 선택적 HS03 대화 입력을 우선 지원할 계획이며, 단일 문장 분석은 별도 검증 대상입니다. 정식 평가 데이터는 출처와 분리 방법을 확정해야 합니다.

`Aigent`는 기존 학습·추론 방법의 참고 자산입니다. `stage2-burnout-multilabel-v1`은 이번 MVP 범위에서 제외합니다. 새 fine-tuning은 기본 모델 연결과 평가 후 필요성을 판단합니다.

## 현재 구현 범위

- 구현: 문자열·대화 Python API, 결정적 Mock, 입력 검증, 문장·대화 CSV의 분석·통계·CLI·CSV/JSON 저장, CSV 전용 웹 화면, 실제 taxonomy-v2 추론 어댑터·Factory, 자동 테스트, 모델 조사 문서.
- 다음 작업: 팀 최종 웹 화면 통합, 실제 브라우저에서의 다운로드 수동 확인, 독립 시험 데이터 평가·동일 조건 모델 비교. 실제 모델의 합성 대화·CSV/웹 워크플로 추론은 검증 기록을 참고하세요.
- 문자열 CSV는 `id,text` 형식으로 공통 Mock 분석과 결과 저장까지 지원합니다.
- 대화 CSV는 필수 `id,hs01,hs02`와 선택 `hs03`을 읽고 공통 대화 API의 단건·배치 분석과 결과 저장을 지원합니다. 대화 한 행에 결과 한 건을 붙이며 원문을 유지합니다.
- 기존 `app/streamlit_app.py`는 기본 화면 단계입니다. 별도 HTTP API 서버는 아직 없습니다.
- CSV 전용 웹 연동 화면은 `app/csv_app.py`로 실행합니다. 대화 CSV 업로드·분석·표·통계·CSV/JSON 다운로드와 서버 설정을 통한 예측기 교체를 지원합니다. [CSV 웹 화면 안내](docs/csv_web.md)
- 개발 계획과 담당별 산출물은 [진행 계획](docs/development_plan.md)에서 관리합니다.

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

CSV 업로드·다운로드 연결 화면은 다음 명령으로 실행합니다.

```bash
python -m streamlit run app/csv_app.py --server.address 127.0.0.1 --server.port 8501 --server.maxUploadSize 20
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

위 문자열 예제는 개발용 mock 호출입니다. 대화 입력은 다음 공통 API를 사용합니다.

```python
from koemokit import ConversationInput, predict_conversation, predict_conversations

conversation = ConversationInput(hs01="오늘 프로젝트를 끝냈어.", hs02="마음이 가벼워.")
one = predict_conversation(conversation)
many = predict_conversations([conversation])
```

예측기를 지정하지 않은 대화 API 호출은 개발용 Mock을 사용합니다. 실제 모델은 아래 명시적 어댑터를 로드한 뒤 `predictor=`로 전달합니다. 자세한 타입·길이 제한·CSV 연결 방법은 [대화 API 공통 규격](docs/conversation_api.md)을 참고하세요.

[API와 입력·오류 규칙](docs/api.md) · [기존 Aigent 모델과 비교 후보 검토](docs/model_review.md)

UI 없이 CSV·CLI의 단건·배치 및 CSV/JSON 결과를 비교하는 실행 방법은 [실제 모델 연결 검증 안내](docs/model_integration_check.md)를 참고하세요. 실제 예측기와 가중치 접근이 있어야 실제 모델 통합 검증을 완료할 수 있습니다.

## 실제 taxonomy-v2 모델 사용 (선택 설치)

기본 패키지는 Mock만으로 동작합니다. 실제 추론은 모델 의존성을 설치하고 Hugging Face 비공개 저장소 접근 권한 또는 로컬 Aigent artifact가 있을 때만 가능합니다.

```powershell
.\\.venv\\Scripts\\python.exe -m pip install -e ".[dev,model]"
.\\.venv\\Scripts\\hf.exe auth login
.\\.venv\\Scripts\\python.exe -m koemokit.csv_cli analyze data/examples/sample_dialogues.csv --input-format dialogue --factory koemokit.taxonomy:create_taxonomy_predictor --batch --output taxonomy_results.csv
```

로컬 artifact는 `KOEMOKIT_MODEL_PATH`로 지정하고, **상대 경로는 `KOEMOKIT_MODEL_SOURCE=local`로 명시**하거나 Python에서 `Path(...)`를 사용해 주세요. `KOEMOKIT_LOCAL_FILES_ONLY`는 네트워크 사용 여부를 제어하는 별도 설정으로, 모델 출처 지정과 다릅니다.

```powershell
$env:KOEMOKIT_MODEL_SOURCE = "local"
$env:KOEMOKIT_MODEL_PATH = ".\\models\\taxonomy-v2"
$env:KOEMOKIT_LOCAL_FILES_ONLY = "true"
Remove-Item Env:KOEMOKIT_MODEL_REVISION -ErrorAction SilentlyContinue
.\\.venv\\Scripts\\python.exe -m koemokit.csv_cli analyze data/examples/sample_dialogues.csv --input-format dialogue --factory koemokit.taxonomy:create_taxonomy_predictor --batch --output local_results.json
```

Streamlit은 같은 모델 Factory를 `KOEMOKIT_PREDICTOR_FACTORY=koemokit.taxonomy:create_taxonomy_predictor`로 지정해 실행합니다. 실제 모델은 top-1 softmax 점수를 반환하지만, 이 점수는 보정된 정확도가 아니며 현재 Aigent의 confidence/margin 기권 정책은 적용되지 않습니다. 정식 시험셋의 성능 평가는 아직 별도 작업입니다.

[실제 어댑터 설치·설정·실행 안내](docs/taxonomy_adapter.md) · [합성 데이터 실제 추론 검증 기록](docs/taxonomy_verification.md)

## 데이터 주의사항

- `data/examples/`에는 팀이 직접 작성했거나 재배포가 명확히 허용된 소량의 예제만 둡니다.
- AI Hub 등 별도 약관이 있는 데이터의 원본, 가공본, 인증정보는 커밋하지 않습니다.
- 정식 평가 데이터의 출처와 분리 방법은 팀 합의 후 문서화합니다.

## 라이선스

아직 선택하지 않았습니다. 공개 범위와 의존 모델/데이터의 조건을 검토한 뒤 결정합니다. 자세한 내용은 [LICENSE-TODO.md](LICENSE-TODO.md)를 참고하세요.

## CSV파트

CSV 입출력, 입력 검증, 모델 연결, 통계와 CLI는 [CSV파트 사용 안내](docs/csv_part.md)를 참고하세요.

```bash
python -m koemokit.csv_cli validate data/examples/sample_sentences.csv
python -m koemokit.csv_cli analyze data/examples/sample_sentences.csv --factory koemokit.csv_adapter:create_mock_analyzer --batch --output results.csv
python -m koemokit.csv_cli summarize results.csv
python examples/csv_demo.py
```

데모와 위 `analyze` 명령은 팀 공통 Mock을 사용합니다. 실제 감정 분류 성능을 뜻하지 않습니다.
공통 `Prediction.label`을 CSV의 `emotion`으로 연결하고, `is_mock`, `model_id`,
`label_set_version`을 결과에 함께 저장합니다. 미제공 점수와 미판정 검토 여부는
`None`으로 유지합니다. 기존 `results.csv`에는 기본적으로 덮어쓰지 않습니다.
대화 CSV의 실제 taxonomy-v2 예측기 연결은 선택 Factory를 통해 검증했으며, 최종 통합 웹 화면에서 파일 업로드·다운로드를 직접 조작하는 수동 확인은 별도입니다.

Windows PowerShell에서는 가상환경을 활성화하지 않고 다음처럼 실행할 수 있습니다.
CSV CLI와 데모는 Windows 실행 진입점에서 한글 출력을 UTF-8로 설정합니다.

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m koemokit.csv_cli validate data/examples/sample_sentences.csv
.\.venv\Scripts\python.exe -m koemokit.csv_cli analyze data/examples/sample_sentences.csv --factory koemokit.csv_adapter:create_mock_analyzer --batch --output results.csv
.\.venv\Scripts\python.exe examples/csv_demo.py
```

대화 CSV 한 행은 같은 사용자가 순서대로 한 말(`hs01`, `hs02`, 선택 `hs03`)을 담은 대화 한 건입니다. AI·상담사 답변을 넣지 않으며 대화 전체에 결과 한 건이 대응합니다. 아래 명령은 팀 대화 Mock을 명시적으로 선택합니다. 실제 학습 모델의 성능을 나타내지 않으며 결과에는 `is_mock=True`, `model_id=mock-conversation-v1`, `confidence=None`이 유지됩니다. 상세 규격은 [대화 CSV 안내](docs/dialogue_csv.md)를 참고하세요.

```bash
python -m koemokit.csv_cli validate data/examples/sample_dialogues.csv --input-format dialogue
python -m koemokit.csv_cli analyze data/examples/sample_dialogues.csv --input-format dialogue --factory koemokit.csv_adapter:create_mock_conversation_analyzer --batch --output dialogue_results.csv
python -m koemokit.csv_cli summarize dialogue_results.csv --input-format dialogue
python examples/dialogue_csv_demo.py
```
## 통합 Streamlit 웹 UI 실행

프로젝트 루트 디렉터리에서 다음 명령어를 실행합니다.

```bash
python -m streamlit run app/streamlit_app.py
```

통합 화면에서는 CSV 대화 분석을 사용할 수 있습니다. 단일 문장 분석은 현재 준비 중이며 입력창과 분석 버튼이 비활성화되어 있습니다.

기본적으로 Mock 예측기를 사용합니다. 실제 모델을 사용하려면 서버 환경 변수 `KOEMOKIT_PREDICTOR_FACTORY`에 사용할 예측기 팩토리를 `모듈명:함수명` 형식으로 설정해야 합니다.