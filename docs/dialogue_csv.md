# 대화 CSV 읽기·분석·결과 저장

한 행에 분석 대상인 같은 사용자가 순서대로 한 발화를 담고, 모델에 전달하기 전에 입력 구조를 검사합니다. 필수 `hs01`, `hs02`, 선택 `hs03`과 발화당 2,000자 제한을 적용하고, 기존 CSV처럼 `id`로 행을 추적합니다.

```text
CSV 한 행 = 같은 사용자의 대화 한 건 = ConversationInput 한 개 = 예측 결과 한 건
```

`hs01`은 사용자의 첫 번째 말, `hs02`는 두 번째 말, `hs03`은 선택적인 세 번째 말입니다. AI·상담사·다른 사람의 답변은 이 컬럼에 넣지 않습니다. 세 발화를 함께 분석하는 구조이며, 각 발화별로 감정 결과 세 건을 만들지 않습니다. 세 번째 발화가 없으면 비워 두고 두 발화만 사용합니다. 누락 발화를 복제하거나 문장 하나를 임의로 나눠 채우지 않습니다.

CSV 읽기·입력 검사, 공통 대화 API의 단건·배치 호출, 통계와 CSV/JSON 저장을 제공합니다. 예제는 팀 공통 대화 Mock을 명시적으로 사용합니다. 실제 모델의 발화 결합·정규화·토큰화는 `ConversationInput` 원본을 받는 모델 어댑터에서 처리합니다.

## 입력 형식

```csv
id,hs01,hs02,hs03,note
001,내일 팀 발표가 있어.,실수할까 봐 계속 걱정돼.,그래서 준비한 내용을 몇 번이나 확인했어.,사용자 발화 세 개
002,오늘 계획했던 일을 모두 끝냈어.,마음이 가벼워졌어.,,사용자 발화 두 개
```

| 컬럼 | 규칙 |
|---|---|
| `id` | 필수 문자열, 빈 값·앞뒤 공백 불가, 기본 중복 불가. `001` 같은 선행 0 유지 |
| `hs01` | 같은 사용자의 첫 번째 발화. 필수 문자열, 빈 값·공백만 있는 값 불가, 원문 기준 최대 2,000자 |
| `hs02` | 같은 사용자의 두 번째 발화. 필수 문자열, 빈 값·공백만 있는 값 불가, 원문 기준 최대 2,000자 |
| `hs03` | 같은 사용자의 세 번째 발화. 선택 컬럼으로 생략·빈 셀·공백 허용. 존재하면 문자열이며 최대 2,000자 |
| 추가 컬럼 | 컬럼 이름과 원래 셀 값을 보존. 예: `note` |

컬럼 이름은 소문자를 포함해 위 이름과 정확히 일치해야 합니다. 발화 길이는 Python `len()` 기준으로 공백과 줄바꿈을 포함해 검사하며, 2,000자는 허용하고 2,001자는 오류입니다. `hs03`도 공백만 있더라도 길이 제한을 적용합니다.

원문 앞뒤 공백·인용된 쉼표·따옴표·줄바꿈을 그대로 보존합니다. `hs03` 컬럼이 없으면 임의로 추가하지 않으며, 빈 셀이 있으면 빈 문자열로 유지합니다. NULL 문자, 중복 헤더, 필수 헤더 누락, 행의 컬럼 수 불일치는 오류입니다. 잘못된 행을 자동 삭제하지 않습니다.

## 실행 방법

저장소 루트에서 패키지를 설치한 뒤 실행합니다.

```bash
python -m pip install -e ".[dev]"
python -m koemokit.csv_cli validate data/examples/sample_dialogues.csv --input-format dialogue
python -m koemokit.csv_cli analyze data/examples/sample_dialogues.csv --input-format dialogue --factory koemokit.csv_adapter:create_mock_conversation_analyzer --batch --output dialogue_results.csv
python -m koemokit.csv_cli summarize dialogue_results.csv --input-format dialogue
python examples/dialogue_csv_demo.py
```

Windows PowerShell에서 가상환경을 직접 지정할 때는 다음과 같이 실행합니다.

```powershell
.\.venv\Scripts\python.exe -m koemokit.csv_cli validate data/examples/sample_dialogues.csv --input-format dialogue
.\.venv\Scripts\python.exe -m koemokit.csv_cli analyze data/examples/sample_dialogues.csv --input-format dialogue --factory koemokit.csv_adapter:create_mock_conversation_analyzer --batch --output dialogue_results.csv
.\.venv\Scripts\python.exe -m koemokit.csv_cli summarize dialogue_results.csv --input-format dialogue
.\.venv\Scripts\python.exe examples/dialogue_csv_demo.py
```

성공하면 검사 명령은 `대화 CSV 검증 완료: 3행`, 분석 명령은 `대화 CSV 분석 완료: 3행`과 출력 경로를 표시하고 종료코드 0으로 끝납니다. 입력이나 분석 결과가 잘못되면 오류 메시지와 종료코드 2를 반환합니다. 가능한 경우 오류에 데이터 행 번호와 컬럼 이름을 포함합니다.

`--input-format dialogue`는 `validate`, `analyze`, `summarize`에서 대화 형식을 선택합니다. 생략하면 기존 `id,text` 문장 CSV 경로를 사용합니다. 분석에는 `predict_conversation(ConversationInput)` 메서드가 있는 예측기를 반환하는 factory를 지정합니다. 예제 factory는 `MockPredictor`를 명시적으로 생성하며, 기존 문장 전용 factory를 대화 모드에 지정하면 오류입니다.

`--batch`를 주면 전체 입력을 먼저 검사한 뒤 기본 32건씩 공통 `predict_conversations()`에 전달합니다. `--batch-size`는 1~256을 지원합니다. 배치 옵션이 없으면 공통 `predict_conversation()`을 행마다 호출합니다. 두 방식 모두 한 행당 결과 하나를 반환하며, 모델 실패 시 Mock으로 자동 전환하거나 일부 결과만 저장하지 않습니다.

출력 확장자는 `.csv`, `.json`입니다. 기존 출력 파일은 기본적으로 보호하며 명시적인 `--overwrite`로 교체할 수 있습니다. 입력 파일 자체는 덮어쓸 수 없습니다. `summarize`는 저장된 결과 CSV를 읽어 통계를 출력합니다.

데모는 대화 CSV 읽기·검사 → 팀 대화 Mock 배치 호출 → 통계 → CSV/JSON 저장 → 결과 CSV 재읽기 확인까지 실행하고 새 임시 폴더의 경로를 출력합니다. Mock은 실제 학습 모델의 추론이나 성능 평가가 아닙니다.

## Python 및 웹 업로드 연결

```python
from koemokit.csv_adapter import create_mock_conversation_analyzer
from koemokit.dialogue_csv import read_dialogue_csv
from koemokit.dialogue_batch import (
    analyze_dialogue_rows, summarize_dialogue_results,
    dialogue_results_json_bytes, read_dialogue_results_csv,
)
from koemokit.csv_io import csv_bytes, write_csv

rows = read_dialogue_csv("data/examples/sample_dialogues.csv")
predictor = create_mock_conversation_analyzer()
results = analyze_dialogue_rows(rows, predictor, use_batch=True)
summary = summarize_dialogue_results(results)

write_csv("dialogue_results.csv", results)
restored = read_dialogue_results_csv("dialogue_results.csv")
csv_download = csv_bytes(results)
json_download = dialogue_results_json_bytes(results)
```

웹 업로드 파일도 `read_dialogue_csv(uploaded_file)`로 읽습니다. 위치 이동이 가능한 파일은 처음부터 읽고 원래 읽기 위치로 되돌리며, 파일을 닫지 않으므로 반복해서 읽을 수 있습니다. 위치 이동이 불가능한 스트림은 현재 위치부터 읽습니다.

기본 인코딩은 UTF-8/BOM입니다. CP949 파일은 Python에서 `encoding="cp949"`, CLI에서 `--encoding cp949`를 지정합니다. 자동 인코딩 추측과 XLSX는 지원하지 않습니다.

기본 제한은 파일 20 MiB, 데이터 행 100,000개이며 `max_bytes`, `max_rows`로 조정할 수 있습니다. CSV 파서의 필드 크기 제한도 적용됩니다. `require_unique_ids=False`를 명시하면 중복 ID를 허용할 수 있지만 기본은 중복 오류입니다.

웹에서는 업로드 파일을 읽고 `analyze_dialogue_rows()`가 반환한 행으로 표를 만듭니다. `csv_download`, `json_download`는 다운로드 버튼의 데이터로 전달할 수 있습니다. `summary["emotions"]`의 `ratio`는 0~1이므로 백분율 표시 시 100을 곱합니다. `is_mock=True`를 가상 분석으로 표시하고 `confidence=None`을 실제 확률이나 0%로 표시하지 않습니다.

`write_csv()`와 `csv_bytes()`는 공통 직렬화 함수입니다. 메모리에서 원본 행을 직접 만들거나 수정했다면 `validate_dialogue_rows()`, 결과 행을 수정했다면 `validate_dialogue_results()`로 검사합니다. 기존 파일 보호와 표시용 수식 이스케이프 옵션은 [CSV파트 안내](csv_part.md)를 따릅니다.

## 결과 형식과 통계

원래 `id`, 각 발화, 추가 컬럼, 행 순서를 그대로 두고 결과 여섯 컬럼만 덧붙입니다. 없는 `hs03`이나 표시용 `text` 컬럼을 임의로 만들지 않습니다. 원래 추가 컬럼으로 `text`가 있어도 그 값을 덮어쓰지 않습니다.

| 결과 컬럼 | 규칙 |
|---|---|
| `emotion` | 공통 `Prediction.label` 또는 반환 딕셔너리의 감정 값 |
| `confidence` | 유한한 0~1 점수 또는 `None`. 대화 Mock은 `None` |
| `needs_review` | 검토 필요 `True`, 불필요 판정 `False`, 미판정 `None` |
| `model_id` | 대화 Mock은 `mock-conversation-v1` |
| `is_mock` | 대화 Mock은 `True`. 미제공 시 `None` |
| `label_set_version` | 팀 기본값은 `remind-coarse-v2`. 미제공 시 `None` |

입력에 이 여섯 컬럼 중 하나가 이미 있으면 기존 값을 덮어쓰지 않고 오류로 처리합니다. 분석기가 점수나 검토 여부를 주지 않으면 `None`을 유지하며 CSV 빈 셀, JSON `null`로 저장합니다. `read_dialogue_results_csv()`는 점수와 bool을 원래 자료형으로 복원합니다. 일반 `read_dialogue_csv()`는 모든 셀을 문자열로 읽습니다.

`summarize_dialogue_results()`는 전체 대화 수 `total`, 감정별 개수·비율 `emotions`, 검토 상태별 개수 `review`를 반환합니다. 미판정을 검토 불필요에 합산하지 않습니다. 이 통계는 대화별 예측 분포이며 Accuracy/Macro-F1 평가가 아닙니다. `labels=[...]`로 허용 감정 목록을 제한할 수 있습니다.

검토 임계값은 기본으로 정하지 않습니다. `review_threshold` 또는 CLI의 `--review-threshold`를 지정하면 점수가 있고 모델의 검토 판정이 없을 때만 적용합니다. 모델의 명시적 판정이 우선이며 점수가 없으면 미판정입니다.

## ConversationInput 연결 구조

[공통 대화 API 규격](conversation_api.md)에 따라 CSV 한 행을 입력 객체 한 개로 변환합니다. `conversations_from_rows()`는 발화 순서와 원문을 유지하고, 선택 열이 없을 때만 `hs03=None`을 전달합니다. 빈 셀·공백은 원형대로 전달하며 공통 타입이 없는 선택 발화로 처리합니다. `analyze_dialogue_rows()` 내부에서도 이 함수를 사용합니다.

```python
from koemokit import ConversationInput, MockPredictor, predict_conversations
from koemokit.dialogue_csv import read_dialogue_csv

rows = read_dialogue_csv("data/examples/sample_dialogues.csv")
conversations = [
    ConversationInput(
        hs01=row["hs01"],
        hs02=row["hs02"],
        hs03=row.get("hs03"),
    )
    for row in rows
]
predictions = predict_conversations(conversations, predictor=MockPredictor())
# 예제 CSV 3행 → ConversationInput 3개 → Prediction 3개
```

이 직접 호출 예시는 예제 3행을 한 번에 처리합니다. 큰 CSV는 `analyze_dialogue_rows(..., use_batch=True)`를 사용하면 공통 배치 제한에 맞게 나누어 호출합니다. 반환된 `Prediction.text`는 `conversation.text`와 대조해 순서와 반환 형식을 검사할 때만 사용하며 원래 발화 필드를 대체하지 않습니다. `hs01`, `hs02`, `hs03`을 각각 독립 예측에 전달하거나 합친 문자열을 기존 `predict(text)`에 전달하지 않습니다.

## 팀 연결 시 확인할 사항

- CSV 입력 검사의 `id`, `hs01`, `hs02`, 선택 `hs03` 규칙과 공통 대화 타입의 일치
- 대화 분석 함수의 입력·반환 형식과 배치 처리 규칙
- 발화 결합·정규화·구분자·토큰화는 모델 어댑터에서 정의
- 웹 업로드 → 입력 검사 → 공통 대화 분석 → 원문과 결과 저장의 전체 흐름

CSV와 공통 대화 Mock 연결·결과 저장은 구현했습니다. 실제 모델 담당자가 `predict_conversation(ConversationInput)`을 제공하면 그 예측기를 `analyze_dialogue_rows()`에 전달해 같은 경로로 검증합니다. 실제 모델 로딩·학습 전처리는 모델 담당 범위입니다. 별도 [CSV 웹 화면](csv_web.md)에서 업로드·분석·결과 다운로드 흐름을 제공하며, 웹 담당의 기존 화면 통합과 실제 모델 검증을 이어갑니다.

## 검증 기록

2026-10-27, Windows / Python 3.11.9 / pytest 9.1.1에서 `python -m pytest -q`로 **225개 통과**(`225 passed in 3.87s`)를 확인했습니다. 기존 테스트 169개와 새 대화 CSV·CLI 테스트 56개를 포함합니다.

새 테스트는 필수·선택 발화, 각 컬럼의 2,000자/2,001자 경계, 공백 처리, ID·원문·추가 컬럼 보존, 한글 인코딩, 업로드 읽기 위치 복원, 파일·행 수 제한, 별도 CLI 프로세스의 정상·오류 출력을 확인합니다. 기존 문장 분석 명령의 동작도 함께 검사했습니다.

예제 CSV 3행의 CLI 검사와 데모의 저장 후 재읽기를 확인했습니다. wheel 빌드도 성공했으며, 빌드된 wheel에서 `dialogue_csv` 모듈을 직접 import해 예제를 읽고 ID·선택 발화 보존을 확인했습니다.

같은 사용자 발화 예제로 수정한 뒤 예제 보존 테스트와 데모 재실행도 통과했습니다. 공통 대화 API PR #3의 커밋 `9182084` 원문을 별도 프로세스에 불러와, 실제 예제 3행이 `ConversationInput` 3개와 `Prediction` 3개로 연결되는지 추가 확인했습니다. 이 임시 조합 검증에서는 단일 문장 API 호출을 차단해도 통과했고, 원문·빈 `hs03`·추가 컬럼과 Mock의 `confidence=None`을 보존했습니다. 당시의 임시 조합 검증은 대화 CSV CLI 분석 기능 구현과 구분해 기록했습니다.

### 공통 대화 API와 CSV 분석·저장 연결 — 2026-10-27

PR #3과 #4가 병합된 `main` 커밋 `ced5ed3`에서 새 분석·저장 기능을 추가했습니다. 같은 Windows / Python 3.11.9 / pytest 9.1.1 환경의 전체 테스트는 **314개 통과**(`314 passed in 9.25s`)입니다. 병합된 기존 테스트 266개와 새 대화 분석·CLI 테스트 48개를 포함합니다.

새 검증은 실제 공통 대화 API의 단건·배치 결과 일치, 한 행당 한 결과, 세 발화가 각각 2,000자인 입력, 전체 입력 사전 검사, 배치 기본 32건·최대 256건, 오류 원인 전달과 Mock 대체 방지, 원문·추가 `text` 컬럼 보존, CSV/JSON 타입 복원과 통계를 포함합니다. 별도 CLI 프로세스에서 두 출력 형식과 단건·배치 모드, 잘못된 factory·입력, 기존 파일·입력 파일 보호, 기존 문장 분석 경로도 확인했습니다.

수정한 데모로 대화 CSV 3행이 결과 3행으로 저장되는 것을 실행 확인했습니다. 각 행의 `is_mock=True`, `confidence=None`과 원래 발화를 보존하며, 감정별 개수·비율과 검토 미판정 3건을 집계합니다. 실제 학습 모델과 웹 화면의 통합 검증은 다음 단계입니다.

wheel 빌드 후 해당 wheel에서 새 분석 모듈을 직접 import하고, 메모리 업로드 파일 읽기 → 공통 대화 Mock 분석 → CSV/JSON 다운로드 바이트 생성 → 결과 재읽기까지 확인했습니다. 저장한 데모 CSV와 JSON의 결과도 일치합니다. 이는 웹에 전달할 데이터 흐름 검사이며 실제 Streamlit 화면 검증은 별도로 진행합니다.
