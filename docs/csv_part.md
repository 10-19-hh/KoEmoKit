# CSV파트: 팀 연동 및 사용 안내

CSV 파일에 담긴 문장을 읽고 검증한 뒤, 분석기의 예측 결과를 원문에 붙여 통계와 결과 파일을 만드는 모듈입니다. 이 문서는 모델·웹·평가 담당자가 CSV 기능을 연결할 때 필요한 입력·출력 형식, 사용법, 검증 범위를 설명합니다.

```text
CSV 입력(id, text) → 입력 검사 → 분석기 호출 → 예측 결과 정리 → 감정별 통계 → CSV/JSON 저장
```

기능 코드, 테스트, 실행 예제는 모두 Python으로 작성했습니다. 최신 `main`의 공통 API·`Prediction`을 사용하며, 모델 로딩과 웹 화면은 해당 기능에서 연결합니다. 팀 라벨 버전은 `remind-coarse-v2`이고 분노·기쁨·불안·당황·슬픔·무기력입니다. CSV 함수의 `labels` 인자는 다른 분석기와의 연결에도 사용할 수 있도록 유지하며, 검토 임계값은 호출자가 지정합니다.

## 1. 구현 범위와 담당별 연결 지점

CSV 입출력, 입력 검사, 공통 `Prediction` 연결, 문장별·배치 처리, 통계, CSV/JSON 다운로드 데이터 생성, CSV 전용 CLI와 자동 테스트를 포함합니다.

| 담당 | 연결할 내용 |
|---|---|
| 모델 | `predict(text)`를 제공하는 분석기를 `analyze_rows()`에 전달합니다. 반환 형식과 배치 규칙은 5절을 참고합니다. |
| 웹 | 업로드 파일을 읽고 분석 결과 표·통계·다운로드 데이터를 받아 화면에 표시합니다. 함수 호출 예시는 6절에 있습니다. |
| 평가 | CSV파트의 예측 분포 통계와 정답 기반 성능 평가를 구분하고, 감정 목록과 검토 임계값 규칙을 함께 확인합니다. |

현재 팀 공통 Mock으로 단건·배치 호출, CSV/JSON 저장·재읽기와 CLI 실행을 검증했습니다. Mock 결과는 `is_mock=True`, `model_id="mock-v1"`, `confidence=None`으로 저장됩니다. 실제 학습 모델과 Streamlit 화면에서의 통합 실행은 후속 작업입니다. Mock의 감정값은 동작 확인용이며 모델 정확도 근거로 사용할 수 없습니다.

## 2. 설치 및 실행

팀 저장소 루트에서 기존 설치 방식을 사용합니다.

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
python -m koemokit.csv_cli validate data/examples/sample_sentences.csv
python examples/csv_demo.py
```

데모는 임시 폴더를 새로 만들고 저장 경로를 출력합니다. 같은 명령을 다시 실행해도 기존 파일을 덮어쓰지 않습니다. CSV 모듈 자체는 Python 표준 라이브러리만 사용합니다. 팀 전체 설치는 기존 `pyproject.toml`의 pandas/streamlit/pytest 설정을 따릅니다.

### Windows PowerShell

처음 실행할 때는 저장소 루트에서 가상환경을 만들고 패키지를 설치합니다. 가상환경 활성화 명령 없이 해당 환경의 Python을 직접 실행할 수 있습니다.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m koemokit.csv_cli validate data/examples/sample_sentences.csv
.\.venv\Scripts\python.exe -m koemokit.csv_cli analyze data/examples/sample_sentences.csv --factory koemokit.csv_adapter:create_mock_analyzer --batch --output results.csv
.\.venv\Scripts\python.exe examples/csv_demo.py
```

CSV CLI와 데모는 Windows 실행 진입점에서 stdout/stderr를 UTF-8로 설정하므로 `-X utf8` 없이 한글을 출력할 수 있습니다. 라이브러리를 import하거나 `main()`을 직접 호출할 때는 출력 설정을 바꾸지 않습니다. CSV 파일의 읽기 인코딩은 별도 규칙이며, CP949 파일은 기존과 같이 `--encoding cp949`를 지정합니다.

## 3. 파일 구성

| 파일 | 역할 |
|---|---|
| `src/koemokit/csv_io.py` | CSV 읽기, 입력 검사, 다운로드 데이터 생성, 파일 저장 |
| `src/koemokit/batch.py` | 예측 결과 변환, 분석기 호출, 결과 검사, 통계, 결과 CSV 자료형 복원 |
| `src/koemokit/csv_cli.py` | 명령줄에서 입력 검사·분석·통계 실행 |
| `src/koemokit/csv_adapter.py` | 팀 공통 API와 CSV 단건·배치 호출 연결, 명시적 Mock factory |
| `src/koemokit/_console.py` | Windows 실행 진입점의 UTF-8 출력 설정 |
| `tests/test_csv.py` | 정상·오류 입력, 모델 연결, 파일 보호, CLI 테스트 |
| `tests/test_csv_adapter.py`, `tests/test_csv_cli_output.py` | 실제 공통 Mock 배치·저장과 별도 CLI 프로세스의 한글 출력 테스트 |
| `examples/csv_demo.py` | 팀 공통 Mock을 사용하는 배치 실행 예제 |

## 4. CSV 입력 규격

```csv
id,text
001,오늘 계획한 일을 끝내서 마음이 가볍다.
002,갑자기 일정이 바뀌어서 어떻게 해야 할지 모르겠다.
```

`id`, `text`는 필수입니다. 모든 셀은 문자열로 읽으므로 `001`, `NA`, `False`가 숫자/결측치/bool로 바뀌지 않습니다. 행 순서, 원문, 추가 컬럼은 유지합니다. 원문 공백을 일괄 제거하거나 잘못된 행을 자동 삭제하지 않습니다.

이 형식은 현재 문자열 API와 Mock을 연결하는 개발용 규격입니다. `id`, `hs01`, `hs02`, 선택 `hs03` 대화 CSV는 별도 읽기·입력 검사와 `analyze_dialogue_rows()`로 공통 대화 API에 연결합니다. [대화 CSV 안내](dialogue_csv.md)에 단건·배치 분석과 결과 CSV/JSON 저장·통계 실행법을 정리했습니다. 기존 `text` 컬럼을 실제 모델의 대화 입력으로 임의 변환하지 않습니다.

현재 기본 정책은 다음과 같으며 팀 리뷰 후 조정할 수 있습니다.

- 중복 컬럼명, 필수 컬럼 누락, 빈 `id`/`text`, 중복 `id`, 컬럼 수 불일치는 오류입니다.
- `id` 앞뒤 공백은 오류입니다. `text` 앞뒤 공백과 인용된 줄바꿈은 보존합니다.
- 완전히 빈 물리적 줄은 형식상 공백으로 무시합니다. `,`처럼 셀이 있는 빈 행은 오류입니다.
- UTF-8/BOM을 기본으로 읽습니다. CP949는 `encoding="cp949"`를 명시합니다.
- 기본 제한은 20 MiB / 100,000개 데이터 행이며 `read_csv()` 인자로 변경할 수 있습니다.
- Python csv 파서의 필드 크기 제한도 적용되며 초과하면 오류입니다.
- 읽기/검사의 `require_unique_ids=False`는 중복 ID를 허용하지만 분석 파이프라인은 결과 추적을 위해 고유 ID를 요구합니다.
- XLSX, 자동 인코딩 추측, 세미콜론 CSV는 지원하지 않습니다.

## 5. 모델 담당: 분석기 연결과 결과 규격

아래는 호출 구조 예시입니다. `input.csv`를 준비하고 팀 공통 Mock을 명시적으로 생성합니다. 실제 예측기 연결은 아래의 `PredictorAdapter` 설명을 참고합니다.

```python
from koemokit.csv_io import read_csv, write_csv
from koemokit.batch import analyze_rows, summarize_results
from koemokit.csv_adapter import create_mock_analyzer

rows = read_csv("input.csv")
analyzer = create_mock_analyzer()  # 팀 공통 Mock을 명시적으로 선택
results = analyze_rows(rows, analyzer, use_batch=True)
write_csv("results.csv", results)  # 이미 존재하는 출력 파일에는 오류
summary = summarize_results(results)
```

분석기는 `predict(text)`에서 `Prediction(text, label, confidence)` 또는 `label`/`emotion` 키를 가진 딕셔너리를 반환해야 합니다. 원래 입력 컬럼 뒤에 다음 결과 컬럼이 붙습니다.

| 출력 컬럼 | 규칙 |
|---|---|
| `emotion` | 공통 `Prediction.label` 또는 딕셔너리의 `label`/`emotion` 값 |
| `confidence` | 유한한 0~1 숫자 또는 `None`(미제공) |
| `needs_review` | `True`(검토 필요), `False`(검토 불필요로 판정), `None`(미판정) |
| `model_id` | 분석기가 반환한 모델 식별자. 미제공 시 `None` |
| `is_mock` | `True`(가상 분석), `False`(분석기가 실제 분석으로 표시), `None`(정보 없음) |
| `label_set_version` | 분석기가 반환한 라벨 버전. 미제공 시 `None` |

`None`을 0점이나 `False`로 바꾸지 않습니다. CSV에는 빈 셀, JSON에는 `null`로 저장합니다. `read_results_csv()`는 `confidence`, `needs_review`, `is_mock`을 원래 자료형으로 복원하며, `read_csv()`는 의도적으로 모든 값을 문자열로 읽습니다. 메타데이터 3컬럼이 없는 이전 결과 CSV도 읽을 수 있으며, 누락된 정보는 `None`으로 채웁니다. `is_mock`이 없다는 이유로 실제 모델 결과라고 추정하지 않습니다.

분석기가 `needs_review`를 명시하면 그 값을 우선 사용합니다. 값이 없을 때만 호출자가 지정한 `review_threshold`로 `confidence < threshold`를 계산합니다. 점수도 없으면 임계값을 주어도 `None`입니다. 기본 임계값은 없습니다.

`labels=[...]`를 전달하면 허용 라벨을 검사합니다. 생략하면 비어 있지 않은 감정명을 허용합니다. 숫자 라벨은 임의로 해석하지 않으므로 모델 담당자의 어댑터에서 감정명으로 변환해야 합니다.

입력에 결과 6컬럼(`emotion`, `confidence`, `needs_review`, `model_id`, `is_mock`, `label_set_version`) 중 하나라도 있으면 덮어쓰지 않고 오류를 냅니다. 입력의 `label` 컬럼은 원본 참고 라벨로 보존할 수 있습니다. 예측 딕셔너리의 추가 항목(예: `scores`)은 현재 CSV 결과 규격에 포함하지 않습니다.

배치 처리는 `use_batch=True, batch_size=32`로 명시합니다. 분석기에 `predict_batch(list[str])`가 있어야 하고, 입력 순서대로 같은 개수의 결과를 리스트/튜플로 반환해야 합니다. 반환값에 `text`가 있으면 원문과 일치하는지 검사합니다. `text`가 없는 딕셔너리의 의미상 순서까지 CSV 모듈이 독립적으로 확인할 수는 없습니다.

`create_mock_analyzer()`는 단건과 배치 모두 공통 API를 호출하는 `PredictorAdapter`를 반환합니다. 팀 `MockPredictor`에 없는 배치 메서드를 직접 호출하는 대신 공통 `api.predict_batch()`로 연결합니다. 공통 문자열 API의 제한은 문장당 2,000자, 호출당 최대 256개이며 기본 `batch_size=32`는 이 범위 안입니다. CSV 전체 행 수는 여러 배치로 나누어 처리합니다.

실제 모델 담당자가 `predict(text)`를 구현한 예측기를 제공하면 `PredictorAdapter(predictor)`로 같은 호출 경로에 연결할 수 있습니다. 모델 생성·로딩은 해당 예측기에서 명시적으로 수행합니다. 모델 호출에 실패했을 때 Mock으로 자동 전환하지 않습니다.

모델 호출이나 결과 검증에 실패하면 일부 행만 성공한 것처럼 저장하지 않고 오류를 반환합니다.

## 6. 웹·평가 담당: 통계와 다운로드 연결

`emotion_statistics()`는 예측 감정별 개수와 비율을 반환합니다. `ratio`는 **0~1**이므로 웹에서 백분율로 표시할 때 100을 곱합니다. 예를 들어 10개 중 4개는 `0.4`이며 화면에는 `40%`로 표시할 수 있습니다. 라벨 목록을 지정하면 0건인 감정도 포함할 수 있습니다.

`summarize_results()`는 전체 개수(`total`), 감정 분포(`emotions`), 검토 상태별 개수(`review`)를 반환합니다. 검토 상태는 다음과 같이 구분합니다.

| 키 | 의미 |
|---|---|
| `required` | 검토 필요로 표시된 문장 수 |
| `not_required` | 검토 불필요로 판정된 문장 수 |
| `unknown` | 검토 여부가 아직 정해지지 않은 문장 수 |

미판정 문장을 검토 불필요에 합산하지 않습니다. 이 통계는 예측 결과의 분포이며 정답과 비교하는 Accuracy/Macro-F1이 아닙니다. 성능 평가와 임계값 선정은 평가 기능에서 별도로 다룹니다.

다음은 웹 코드에 넣을 호출 예시입니다. `uploaded_file`과 `analyzer`는 웹 기능에서 전달해야 합니다.

```python
from koemokit.csv_io import read_csv, csv_bytes
from koemokit.batch import analyze_rows, summarize_results, results_json_bytes

rows = read_csv(uploaded_file)
results = analyze_rows(rows, analyzer)
table = results                       # 표 표시용; 필요하면 pd.DataFrame(table)
summary = summarize_results(results)
csv_download = csv_bytes(results)     # 다운로드 버튼의 data로 전달
json_download = results_json_bytes(results)
```

읽기 위치를 변경할 수 있는 업로드 파일은 처음부터 읽고 원래 위치로 되돌립니다. 파일을 닫지 않으므로 재실행 때 반복해서 읽을 수 있습니다. 위치를 변경할 수 없는 스트림은 현재 위치부터 읽습니다. 실제 웹 화면에서 업로드·분석·다운로드를 연결한 뒤 통합 확인이 필요합니다.

결과 표에는 `is_mock=True`인 행을 가상 분석으로 표시하고, `is_mock=None`인 행은 분석 유형 미확인으로 구분합니다. `model_id`와 `label_set_version`도 원본 결과와 함께 전달됩니다. 팀 Mock의 `confidence=None`을 0% 또는 실제 예측 확률로 표시하지 않습니다.

## 7. CLI 사용법

CLI는 Python 코드를 터미널 명령어로 실행하는 기능입니다.

| 명령 | 역할 |
|---|---|
| `validate` | CSV 읽기와 입력 유효성 검사 |
| `analyze` | 지정한 분석기로 분석한 뒤 CSV/JSON 저장 |
| `summarize` | 저장된 결과 CSV의 통계 출력 |

```bash
python -m koemokit.csv_cli validate input.csv
python -m koemokit.csv_cli summarize results.csv
python -m koemokit.csv_cli analyze input.csv --factory my_adapter:create_analyzer --output results.csv
```

팀 공통 Mock으로 실행할 때는 저장소에 포함된 factory를 사용할 수 있습니다.

```bash
python -m koemokit.csv_cli analyze data/examples/sample_sentences.csv --factory koemokit.csv_adapter:create_mock_analyzer --batch --batch-size 32 --output results.csv
python -m koemokit.csv_cli summarize results.csv
```

이 factory는 개발용 Mock을 명시적으로 선택합니다. 단건 반복과 배치 모드를 모두 지원하며 결과 파일에도 가상 분석 표시가 유지됩니다.

`my_adapter:create_analyzer`는 팀 분석기를 생성하는 함수 경로로 교체할 자리이며 기본 제공 모델이 아닙니다. 인자 없이 호출하여 분석기를 반환하는 함수를 지정합니다. `--factory`는 Python 코드를 import하므로 신뢰하는 로컬 모듈만 지정해야 합니다. 가상 모델로 자동 대체하거나 외부 모델을 자동 다운로드하지 않습니다.

선택 옵션은 `--batch --batch-size 32`, `--review-threshold 0.8`, `--encoding cp949`입니다. `0.8`은 사용법 예시일 뿐 권장 임계값이 아닙니다. 출력 확장자는 `.csv`와 `.json`을 지원합니다.

성공 종료코드는 0, 처리 실패는 2입니다. 기존 출력 파일을 바꾸려면 `--overwrite`가 필요하지만, 입력 파일 자체나 그 하드링크/심볼릭링크를 출력으로 지정하는 것은 금지합니다. 기존 팀 CLI 이름을 덮어쓰지 않도록 `koemokit.csv_cli` 모듈로 제공합니다.

## 8. 저장 안전성과 제한 사항

저장할 내용을 먼저 생성하고 검사한 뒤 같은 폴더의 임시 파일에서 결과를 공개합니다. 기본은 덮어쓰기 금지이며 경쟁 상태에서도 기존 파일을 바꾸지 않습니다. 명시적 `overwrite`는 한 파일만 교체합니다. 상위 폴더는 먼저 만들어야 합니다.

파일시스템이 hard link를 지원하지 않으면 `OSError`를 내며 다른 방식으로 자동 대체하지 않습니다. 여러 파일 전체의 원자적 저장이나 전원 장애에 대한 내구성은 보장하지 않습니다.

원문 보존이 기본이므로 외부 CSV를 Excel에서 열 때 수식처럼 보이는 입력에 주의해야 합니다. `csv_bytes(results, excel_safe=True)`로 작은따옴표를 붙인 표시용 복사본을 만들 수 있지만, 이 파일은 원문 복원용이 아니며 모든 스프레드시트 앱에 대한 보안을 보장하지 않습니다.

## 9. 검증 결과

기존 Linux 검증은 코드 커밋 `dcfaa218` 기준입니다.

| 항목 | 결과 |
|---|---|
| 실행 환경 | Linux / Python 3.13.5 / pytest 9.0.2 |
| 자동 테스트 | 109개 통과: CSV파트 108개 + 기존 공통 형식 테스트 1개 |
| 예제 실행 | 기존 CSV 3행 읽기·검증, 가상 분석기 연결, 통계 계산, CSV/JSON 저장 확인 |
| 추가 확인 대상 | 실제 팀 Mock 분석기·학습 모델, 실제 웹 화면과의 통합 실행 |

검증 당시 설치와 테스트 명령은 다음과 같습니다.

```bash
python -m pip install --no-deps --no-build-isolation -e .
python -m pytest -q
```

기록된 Linux 테스트 결과는 `109 passed in 0.12s`입니다. 이 검증은 의존 패키지를 새로 설치하지 않은 환경에서 진행했습니다. Python 3.10 문법 파싱은 확인했지만 3.10 런타임에서의 실행 검증은 아닙니다.

### Windows 검증 추가 — 2026-10-27

브랜치 `feat/junwoo-csv`의 커밋 `755d830`을 Windows에 가져와 새 가상환경에서 전체 설치와 실행을 확인했습니다. 아래 실행에서는 Python의 UTF-8 모드를 사용했습니다.

| 항목 | 결과 |
|---|---|
| 실행 환경 | Windows / Python 3.11.9 / pytest 9.1.1 |
| 설치 | 새 `.venv`에서 `python -m pip install -e ".[dev]"` 성공 |
| 의존성 검사 | `python -m pip check`: `No broken requirements found.` |
| 자동 테스트 | `109 passed in 0.59s` |
| CLI 입력 검사 | 예제 CSV 3행 검증 성공 |
| 가상 예제 | 3행 분석 연결, 감정별 통계, CSV/JSON 파일 저장 성공 |
| 남은 통합 확인 | 실제 팀 Mock 분석기·학습 모델 및 실제 웹 화면과의 연결 |

이 시점에는 기본 출력 인코딩이 `cp1252`인 환경에서 `-X utf8` 없이 한글 출력이 실패하는 것을 확인했고 기능 코드는 변경하지 않았습니다. 아래 후속 수정에서 출력 문제를 처리했습니다.

### 팀 공통 API 연결 후 검증 — 2026-10-27

최신 `main` 커밋 `593335b`를 CSV 브랜치에 병합하고 다음을 수정했습니다.

- 결과 파일에 `model_id`, `is_mock`, `label_set_version`을 보존하고, 이전 결과 CSV의 누락값은 `None`으로 복원합니다.
- `PredictorAdapter`와 명시적 Mock factory를 추가해 공통 API의 단건·배치 처리를 연결했습니다.
- 데모를 팀 공통 Mock의 배치 실행으로 바꾸고, Mock 점수는 `None`으로 유지했습니다.
- Windows CLI·데모 실행 진입점에서 UTF-8 출력을 설정했습니다.

검증 환경은 Windows / Python 3.11.9 / pytest 9.1.1입니다. `python -m pytest -q`에서 **169개 통과**(`169 passed in 2.81s`)를 확인했습니다. 기존 CSV·공통 API 검사에 메타데이터 보존, 이전 결과 호환, 공통 Mock 배치, 한글 경로·출력의 실제 CLI 프로세스 검증을 포함합니다. `-X utf8` 옵션 없이 실행했으며, 출력 회귀 테스트는 `PYTHONUTF8=0`에서도 확인합니다.

데모 실행 후 CSV를 다시 읽은 결과와 JSON의 `results`가 일치하며 3행 모두 `is_mock=True`, `model_id="mock-v1"`, `label_set_version="remind-coarse-v2"`, `confidence=None`임을 확인했습니다. wheel 빌드도 성공했고, 빌드한 wheel에서 새 어댑터·출력 모듈을 직접 import하여 공통 Mock 배치 호출을 확인했습니다.

실제 학습 모델 추론, 구조화된 대화 입력 및 웹 화면의 업로드·다운로드 통합은 이 검증 범위에 포함하지 않습니다.

이 결과는 CSV 처리와 함수 연결의 동작 테스트이며 AI 감정 분류 정확도를 의미하지 않습니다.

## 10. 팀 리뷰 요청 및 후속 작업

| 확인할 규격 | 현재 구현 |
|---|---|
| 결과 컬럼 이름 | `emotion`, `confidence`, `needs_review`, `model_id`, `is_mock`, `label_set_version` |
| 미제공·미판정 값 | Python `None`, CSV 빈 셀, JSON `null` |
| 검토 기준 | 모델의 명시적 검토 여부 우선, 미제공 시 지정된 임계값 적용 |
| 잘못된 입력 | 중복 ID, 빈 필수 값, 기존 결과 컬럼과의 충돌은 오류 |
| 감정 목록 | 팀 기본값은 `remind-coarse-v2`; CSV 함수는 `labels` 인자로 허용 목록 지정 가능 |

문장·대화 공통 Mock 연결, 입력·결과 행 수, ID·원문·순서 보존, 검토 상태와 가상 분석 표시, 저장 파일의 통계 일치를 확인했습니다. 대화 분석·결과 저장의 상세 실행법은 [대화 CSV 안내](dialogue_csv.md)를 참고합니다. 후속 작업은 실제 모델 예측기 연결과 웹 화면의 입력부터 다운로드까지 통합 확인입니다.

과제 제출 일정과 Git/PR 작업 절차는 팀의 [`getting_started.md`](getting_started.md), [`team_work_guide.md`](team_work_guide.md) 및 수업 공지를 따릅니다.

## 11. 참고 자료

- 팀 공통 규격: `docs/team_work_guide.md`, `src/koemokit/schema.py`, 공유된 `id`/`text` 입력 형식
- Python csv 문서: https://docs.python.org/3/library/csv.html
- Python dataclasses 문서: https://docs.python.org/3/library/dataclasses.html
