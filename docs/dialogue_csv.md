# 대화 CSV 읽기·입력 검사

한 행에 분석 대상인 같은 사용자가 순서대로 한 발화를 담고, 모델에 전달하기 전에 입력 구조를 검사합니다. 필수 `hs01`, `hs02`, 선택 `hs03`과 발화당 2,000자 제한을 적용하고, 기존 CSV처럼 `id`로 행을 추적합니다.

```text
CSV 한 행 = 같은 사용자의 대화 한 건 = ConversationInput 한 개 = 예측 결과 한 건
```

`hs01`은 사용자의 첫 번째 말, `hs02`는 두 번째 말, `hs03`은 선택적인 세 번째 말입니다. AI·상담사·다른 사람의 답변은 이 컬럼에 넣지 않습니다. 세 발화를 함께 분석하는 구조이며, 각 발화별로 감정 결과 세 건을 만들지 않습니다. 세 번째 발화가 없으면 비워 두고 두 발화만 사용합니다. 누락 발화를 복제하거나 문장 하나를 임의로 나눠 채우지 않습니다.

현재 제공하는 기능은 CSV 읽기·입력 검사와 원문 보존입니다. 대화 분석 API 호출, 발화 결합·정규화·토큰화와 감정 예측은 공통 대화 API 및 모델 어댑터가 준비된 뒤 연결합니다.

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
python examples/dialogue_csv_demo.py
```

Windows PowerShell에서 가상환경을 직접 지정할 때는 다음과 같이 실행합니다.

```powershell
.\.venv\Scripts\python.exe -m koemokit.csv_cli validate data/examples/sample_dialogues.csv --input-format dialogue
.\.venv\Scripts\python.exe examples/dialogue_csv_demo.py
```

성공하면 `대화 CSV 검증 완료: 3행`을 출력하고 종료코드 0으로 끝납니다. 입력이 잘못되면 오류 메시지와 종료코드 2를 반환합니다. 가능한 경우 오류에 데이터 행 번호와 컬럼 이름을 포함합니다.

`--input-format`은 `validate` 명령의 입력 검사 형식을 선택합니다. 생략하면 기존 `id,text` CSV를 검사합니다. 현재 `analyze`와 `summarize`는 기존 문장 분석용이며, 이 변경에서 대화 분석 명령을 추가하지 않습니다.

데모는 대화 CSV 읽기·검사 후 새 임시 폴더에 저장하고, 다시 읽었을 때 원문·컬럼·순서가 같은지 확인합니다. 저장 경로를 출력하며 감정 분석을 실행하지 않습니다.

## Python 및 웹 업로드 연결

```python
from koemokit.dialogue_csv import read_dialogue_csv, validate_dialogue_rows
from koemokit.csv_io import csv_bytes, write_csv

rows = read_dialogue_csv("data/examples/sample_dialogues.csv")
validate_dialogue_rows(rows)

# 입력 검사를 통과한 원문을 파일 또는 다운로드 데이터로 내보내기
write_csv("checked_dialogues.csv", rows)
download_data = csv_bytes(rows)
```

웹 업로드 파일도 `read_dialogue_csv(uploaded_file)`로 읽습니다. 위치 이동이 가능한 파일은 처음부터 읽고 원래 읽기 위치로 되돌리며, 파일을 닫지 않으므로 반복해서 읽을 수 있습니다. 위치 이동이 불가능한 스트림은 현재 위치부터 읽습니다.

기본 인코딩은 UTF-8/BOM입니다. CP949 파일은 Python에서 `encoding="cp949"`, CLI에서 `--encoding cp949`를 지정합니다. 자동 인코딩 추측과 XLSX는 지원하지 않습니다.

기본 제한은 파일 20 MiB, 데이터 행 100,000개이며 `max_bytes`, `max_rows`로 조정할 수 있습니다. CSV 파서의 필드 크기 제한도 적용됩니다. `require_unique_ids=False`를 명시하면 중복 ID를 허용할 수 있지만 기본은 중복 오류입니다.

`write_csv()`와 `csv_bytes()`는 공통 직렬화 함수입니다. 메모리에서 행을 직접 만들거나 수정했다면 먼저 `validate_dialogue_rows()`로 검사합니다. 기존 파일 보호와 표시용 수식 이스케이프 옵션은 [CSV파트 안내](csv_part.md)를 따릅니다.

## ConversationInput 연결 구조

[공통 대화 API 규격(PR #3)](https://github.com/10-19-hh/KoEmoKit/pull/3)이 반영된 환경에서는 CSV 한 행을 입력 객체 한 개로 변환합니다. 발화 순서와 원문을 유지하고, 선택 열이 없을 때만 `hs03=None`이 됩니다. CSV의 빈 셀은 빈 문자열 그대로 전달할 수 있으며 공통 타입이 없는 선택 발화로 처리합니다.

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

이 연결 예시는 공통 대화 API가 필요하며, 현재 대화 CSV CLI는 읽기·입력 검사까지만 실행합니다. 실제 연동에서는 공통 배치 제한에 맞춰 최대 256건씩 호출하고, 반환된 결과를 같은 순서의 CSV 행과 연결합니다. `hs01`, `hs02`, `hs03`을 각각 독립 예측에 전달하거나 합친 문자열을 기존 `predict(text)`에 전달하지 않습니다. 실제 모델의 전처리는 원래 `ConversationInput`을 받는 어댑터에서 처리합니다.

## 팀 연결 시 확인할 사항

- CSV 입력 검사의 `id`, `hs01`, `hs02`, 선택 `hs03` 규칙과 공통 대화 타입의 일치
- 대화 분석 함수의 입력·반환 형식과 배치 처리 규칙
- 발화 결합·정규화·구분자·토큰화는 모델 어댑터에서 정의
- 웹 업로드 → 입력 검사 → 공통 대화 분석 → 원문과 결과 저장의 전체 흐름

공통 대화 API가 확정되면 원문 필드를 유지하며 연결하고, 모델 정보·가상 분석 여부를 포함한 결과 저장을 검증합니다.

## 검증 기록

2026-10-27, Windows / Python 3.11.9 / pytest 9.1.1에서 `python -m pytest -q`로 **225개 통과**(`225 passed in 3.87s`)를 확인했습니다. 기존 테스트 169개와 새 대화 CSV·CLI 테스트 56개를 포함합니다.

새 테스트는 필수·선택 발화, 각 컬럼의 2,000자/2,001자 경계, 공백 처리, ID·원문·추가 컬럼 보존, 한글 인코딩, 업로드 읽기 위치 복원, 파일·행 수 제한, 별도 CLI 프로세스의 정상·오류 출력을 확인합니다. 기존 문장 분석 명령의 동작도 함께 검사했습니다.

예제 CSV 3행의 CLI 검사와 데모의 저장 후 재읽기를 확인했습니다. wheel 빌드도 성공했으며, 빌드된 wheel에서 `dialogue_csv` 모듈을 직접 import해 예제를 읽고 ID·선택 발화 보존을 확인했습니다.

같은 사용자 발화 예제로 수정한 뒤 예제 보존 테스트와 데모 재실행도 통과했습니다. 공통 대화 API PR #3의 커밋 `9182084` 원문을 별도 프로세스에 불러와, 실제 예제 3행이 `ConversationInput` 3개와 `Prediction` 3개로 연결되는지 추가 확인했습니다. 이 임시 조합 검증에서는 단일 문장 API 호출을 차단해도 통과했고, 원문·빈 `hs03`·추가 컬럼과 Mock의 `confidence=None`을 보존했습니다. 이 결과가 현재 대화 CSV CLI에 분석 기능을 추가했다는 의미는 아닙니다.
