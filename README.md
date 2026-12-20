# KoEmoKit

한국어 대화를 여섯 가지 감정으로 분류하고, 검토가 필요한 결과를 골라 살펴보는 4인 팀 오픈소스 프로젝트입니다. Python 패키지와 CLI, Streamlit 웹 화면에서 같은 대화 형식을 사용합니다.

[설치](#빠른-시작) · [웹 UI 실행](#통합-streamlit-웹-ui-실행) · [대화 CSV 규격](docs/dialogue_csv.md) · [모델 연동](docs/taxonomy_adapter.md) · [평가 절차](docs/evaluation_protocol.md)

## 예제 대화로 시작하기

1. 설치 후 Streamlit을 실행하고 **CSV 대화 분석** 탭에서 사이드바의 **예제로 시작**을 선택하거나 [예제 CSV](data/examples/sample_dialogues.csv)를 올립니다.
2. 한 행에는 같은 화자의 발화 두 개(`hs01`, `hs02`)와 선택 발화(`hs03`)가 들어갑니다. 각 행의 `id`를 기준으로 대화 한 건에 결과 하나가 붙는지 확인합니다.
3. 결과의 `is_mock`과 `model_id`를 확인합니다. 기본 Mock은 입력과 저장 흐름을 확인하는 용도입니다. 실제 감정 분류에는 별도의 모델 설정이 필요합니다.

## 목표

- 기존 `edgar1019/aigent-emotion-taxonomy-v2`를 기본 모델로 연결합니다.
- CSV 입력과 예측 결과 저장을 지원하는 패키지/CLI를 만듭니다.
- Streamlit 기반 웹 UI에서 대화 입력, 결과 확인, 검토 대상 선별과 오류 분석을 지원합니다.
- 6개 감정 라벨의 기준과 평가 절차를 문서화합니다.
- 기본 모델을 독립 시험 데이터로 평가한 뒤, 동일 라벨·동일 입력·동일 시험 데이터로 비교 가능한 후보를 벤치마크에 추가합니다.

> 감정 라벨과 ID 순서는 분노·기쁨·불안·당황·슬픔·무기력(`remind-coarse-v2`)입니다. 기본 입력은 같은 사용자의 필수 HS01·HS02와 선택 HS03 발화이며, 한 대화에 결과 한 건을 반환합니다. 실제 모델의 단일 문장 분석은 별도 검증 대상이며 웹에서는 비활성화되어 있습니다.

`Aigent`는 기존 학습·추론 방법의 참고 자산입니다. `stage2-burnout-multilabel-v1`은 이번 MVP 범위에서 제외합니다. 새 fine-tuning은 기본 모델 연결과 평가 후 필요성을 판단합니다.

## 현재 구현 범위

- 구현: 문자열·대화 Python API, 결정적 Mock, 입력 검증, 문장·대화 CSV의 분석·통계·CLI·CSV/JSON 저장, 통합 Streamlit UI, 실제 taxonomy-v2 추론 어댑터·Factory, 자동 테스트.
- 평가 기반: 라벨링 가이드·공개 예제 35개, 학습 데이터 출처·분할·중복 검사, 모델·가중치 검증, 후보 데이터에 결합된 독립 평가 gate, 실제 정답·예측 쌍 공급을 구현했습니다.
- 다음 작업: 실제 모델로 통합 웹 화면의 업로드·다운로드 수동 검증, 평가 지표·오류 분석 구현, 독립 시험 데이터 확보·평가, 동일 조건 모델 비교.
- 문자열 CSV는 `id,text` 형식으로 공통 Mock 분석과 결과 저장까지 지원합니다.
- 대화 CSV는 필수 `id,hs01,hs02`와 선택 `hs03`을 읽고 공통 대화 API의 단건·배치 분석과 결과 저장을 지원합니다. 대화 한 행에 결과 한 건을 붙이며 원문을 유지합니다.
- `app/streamlit_app.py`는 CSV 대화 분석을 포함한 통합 화면입니다. 대화 CSV 업로드·분석·표·통계·CSV/JSON 다운로드와 서버 설정을 통한 예측기 교체를 지원합니다. 단일 문장 분석 탭은 준비 중으로 표시하며 입력창과 버튼을 비활성화했습니다.
- CSV 화면만 사용하려면 `app/csv_app.py`를 실행할 수 있습니다. [CSV 웹 화면 안내](docs/csv_web.md)
- 별도 HTTP API 서버는 아직 없습니다.
- 개발 계획과 담당별 산출물은 [진행 계획](docs/development_plan.md)에서 관리합니다.

## 기본 구조

```text
KoEmoKit/
├─ app/                 # Streamlit UI
├─ data/examples/       # 직접 작성한 공개 예제만 저장
├─ docs/                # 역할, 라벨링, Git/PR 가이드
├─ src/koemokit/        # 패키지 코드
├─ tests/               # 자동 테스트
├─ LICENSE              # MIT License
└─ pyproject.toml
```

## 빠른 시작

Python 3.10 이상이 필요합니다. 아래는 프로젝트 루트에서 실행하는 Windows PowerShell 예제입니다.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m pytest -q
```

가상환경을 활성화하지 않고 해당 환경의 Python을 직접 사용합니다. macOS/Linux에서는 `.venv/bin/python`을 사용하세요. 실제 모델 관련 테스트에는 추가 의존성과 가중치 접근이 필요하며, 준비되지 않은 테스트는 skip될 수 있습니다.

## 통합 Streamlit 웹 UI 실행

설치에 사용한 가상환경에서 다음 명령을 실행합니다.

```bash
python -m streamlit run app/streamlit_app.py --server.address 127.0.0.1 --server.port 8501 --server.maxUploadSize 20
```

Windows PowerShell에서 가상환경을 활성화하지 않았다면 `python` 대신 `.\.venv\Scripts\python.exe`를 사용합니다. 브라우저에서 `http://127.0.0.1:8501`을 열고 CSV 대화 분석 탭에서 파일을 올리거나 사이드바의 '예제로 시작'을 선택하세요.

- 서버 Factory 설정이 없으면 개발용 Mock을 사용합니다. 화면과 결과 파일의 `is_mock`·`model_id`로 분석 유형을 확인할 수 있습니다.
- 점수가 없는 값은 `—`, 검토 여부가 없는 값은 `미판정`으로 표시합니다. 분석기 설정·추론 오류가 발생하면 오류를 표시하며 Mock으로 자동 전환하지 않습니다.
- 감정 분포는 예측 결과의 개수·비율이며 Accuracy나 Macro-F1이 아닙니다.
- 단일 문장 분석 탭은 준비 중입니다. 현재 사용 가능한 입력은 대화 CSV입니다.

CSV 전용 화면도 같은 설정으로 실행할 수 있습니다.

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
.\.venv\Scripts\python.exe -m pip install -e ".[dev,model]"
.\.venv\Scripts\hf.exe auth login
.\.venv\Scripts\python.exe -m koemokit.csv_cli analyze data/examples/sample_dialogues.csv --input-format dialogue --factory koemokit.taxonomy:create_taxonomy_predictor --batch --output taxonomy_results.csv
```

로컬 artifact는 `KOEMOKIT_MODEL_PATH`로 지정하고, **상대 경로는 `KOEMOKIT_MODEL_SOURCE=local`로 명시**하거나 Python에서 `Path(...)`를 사용해 주세요. `KOEMOKIT_LOCAL_FILES_ONLY`는 네트워크 사용 여부를 제어하는 별도 설정으로, 모델 출처 지정과 다릅니다.

```powershell
$env:KOEMOKIT_MODEL_SOURCE = "local"
$env:KOEMOKIT_MODEL_PATH = ".\models\taxonomy-v2"
$env:KOEMOKIT_LOCAL_FILES_ONLY = "true"
Remove-Item Env:KOEMOKIT_MODEL_REVISION -ErrorAction SilentlyContinue
.\.venv\Scripts\python.exe -m koemokit.csv_cli analyze data/examples/sample_dialogues.csv --input-format dialogue --factory koemokit.taxonomy:create_taxonomy_predictor --batch --output local_results.json
```

통합 Streamlit 화면에서 실제 모델을 사용하려면 서버 환경 변수로 Factory를 지정합니다. 아래 명령은 앞서 지정한 로컬 모델 설정을 그대로 사용합니다. Hub 모델을 사용할 때는 [어댑터 설정 안내](docs/taxonomy_adapter.md)를 따르세요.

```powershell
$env:KOEMOKIT_PREDICTOR_FACTORY = "koemokit.taxonomy:create_taxonomy_predictor"
.\.venv\Scripts\python.exe -m streamlit run app/streamlit_app.py --server.address 127.0.0.1 --server.port 8501 --server.maxUploadSize 20
```

실제 모델은 top-1 softmax 점수를 반환합니다. 이 점수는 보정된 정확도가 아니며 현재 Aigent의 confidence/margin 기권 정책은 적용되지 않습니다. 별도 검토 정책이 없으면 `needs_review=None`을 유지합니다.

[실제 어댑터 설치·설정·실행 안내](docs/taxonomy_adapter.md) · [합성 데이터 실제 추론 검증 기록](docs/taxonomy_verification.md)

팀원의 실제 모델 실행 설정, 통합 UI 검증 범위, historical 결과 인계 계약과 새 독립 Test 확보 계획은 [모델·평가 데이터 인계 안내](docs/model_evaluation_handoff.md)에 정리했습니다.

## 라벨링·평가 데이터와 현재 검증 범위

- [라벨링 가이드](docs/labeling_guide.md)와 [직접 작성한 공개 대화 35개](data/examples/eval_dialogues.csv)는 동작 확인과 정성적 오류 분석용입니다. 정식 시험셋과 구분하며, 빈 정답인 상처·중립 사례를 다른 라벨로 임의 변환하지 않습니다. 현재 모델 API는 이런 입력의 자동 검토 판정을 보장하지 않습니다.
- 평가 데이터 도구는 기존 Aigent의 원문·정확한 분할·모델 fingerprint·가중치 SHA-256을 대조하고 중복을 검사합니다. 새 후보의 provenance에 원본 CSV SHA-256을 요구하며, 독립 평가 gate를 후보 데이터셋 fingerprint에 결합합니다.
- 기존 internal Test 4,993건은 실제 모델의 정답·예측 쌍을 공급한 `historical_replay`입니다. 새 독립 시험 성능으로 취급하지 않습니다. 공식 Validation 일부가 내부 Train에 포함돼 있어 공식 Validation 전체도 새 독립 Test로 사용할 수 없습니다.
- 새 독립 Test 확보와 Accuracy·Macro-F1·Confusion Matrix 계산, 오류 분석 함수 연결은 남은 작업입니다. 과거 보고값이나 공개 예제의 성공을 현재 KoEmoKit의 정식 성능으로 표시하지 않습니다. gate 통과는 제출된 사용 이력 아래의 자격이며 이력의 완전성을 증명하지 않습니다.

설치한 환경에서 실행 옵션을 확인할 수 있습니다. 실제 검증·예측에는 접근 권한이 있는 원문·분할 명세·모델 파일과 출력 경로가 필요합니다.

```bash
python examples/prepare_evaluation.py --help
python examples/predict_evaluation.py --help
```

[평가 실행 절차·출력 계약](docs/evaluation_protocol.md) · [데이터 조사·검증 기록](docs/evaluation_data_audit.md)

## 데이터 주의사항

- `data/examples/`에는 팀이 직접 작성했거나 재배포가 명확히 허용된 소량의 예제만 둡니다.
- AI Hub 등 별도 약관이 있는 데이터의 원본, 가공본, 인증정보는 커밋하지 않습니다.
- 새 독립 시험 데이터는 출처·분리 절차·사용 이력을 확인한 뒤 평가합니다. 비공개 원문·분할 명세·평가 산출물은 공개 저장소에 올리지 않습니다.

## 라이선스

KoEmoKit 팀이 직접 작성한 코드·문서·공개 예제는 [MIT License](LICENSE)로 배포합니다.

외부 라이브러리, 참고 자산, 모델 가중치 및 데이터에는 각각의 라이선스와 이용 조건이 적용됩니다. 이 저장소의 MIT 라이선스는 해당 외부 자산의 재배포 권한을 부여하지 않습니다. 적용 범위와 비공개 자료의 취급은 [라이선스 안내](docs/licensing.md)를 참고하세요.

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
