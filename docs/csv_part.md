# CSV파트: 팀 연동 및 사용 안내

CSV 파일에 담긴 문장을 읽고 검증한 뒤, 분석기의 예측 결과를 원문에 붙여 통계와 결과 파일을 만드는 모듈입니다. 이 문서는 모델·웹·평가 담당자가 CSV 기능을 연결할 때 필요한 입력·출력 형식, 사용법, 검증 범위를 설명합니다.

```text
CSV 입력(id, text) → 입력 검사 → 분석기 호출 → 예측 결과 정리 → 감정별 통계 → CSV/JSON 저장
```

기능 코드, 테스트, 실행 예제는 모두 Python으로 작성했습니다. 기존 `schema.py`, `pyproject.toml`, 모델 담당 코드, 웹 화면, 라이선스, 학습 데이터는 변경하지 않았습니다. 감정 목록과 검토 임계값은 팀 합의 전까지 이 모듈이 확정하지 않습니다.

## 1. 구현 범위와 담당별 연결 지점

CSV 입출력, 입력 검사, 공통 `Prediction` 연결, 문장별·배치 처리, 통계, CSV/JSON 다운로드 데이터 생성, CSV 전용 CLI와 자동 테스트를 포함합니다.

| 담당 | 연결할 내용 |
|---|---|
| 모델 | `predict(text)`를 제공하는 분석기를 `analyze_rows()`에 전달합니다. 반환 형식과 배치 규칙은 5절을 참고합니다. |
| 웹 | 업로드 파일을 읽고 분석 결과 표·통계·다운로드 데이터를 받아 화면에 표시합니다. 함수 호출 예시는 6절에 있습니다. |
| 평가 | CSV파트의 예측 분포 통계와 정답 기반 성능 평가를 구분하고, 감정 목록과 검토 임계값 규칙을 함께 확인합니다. |

현재 검증은 가상 분석기를 이용한 CSV 처리와 연결 규격 확인까지입니다. 실제 팀 Mock 분석기·학습 모델 및 실제 Streamlit 화면과의 통합 실행은 확인 전입니다. 데모의 감정과 점수는 가상 값이며 모델 정확도 근거로 사용할 수 없습니다.

## 2. 설치 및 실행

팀 저장소 루트에서 기존 설치 방식을 사용합니다.

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
python -m koemokit.csv_cli validate data/examples/sample_sentences.csv
python examples/csv_demo.py
```

데모는 임시 폴더를 새로 만들고 저장 경로를 출력합니다. 같은 명령을 다시 실행해도 기존 파일을 덮어쓰지 않습니다. CSV 모듈 자체는 Python 표준 라이브러리만 사용합니다. 팀 전체 설치는 기존 `pyproject.toml`의 pandas/streamlit/pytest 설정을 따릅니다.

## 3. 파일 구성

| 파일 | 역할 |
|---|---|
| `src/koemokit/csv_io.py` | CSV 읽기, 입력 검사, 다운로드 데이터 생성, 파일 저장 |
| `src/koemokit/batch.py` | 예측 결과 변환, 분석기 호출, 결과 검사, 통계, 결과 CSV 자료형 복원 |
| `src/koemokit/csv_cli.py` | 명령줄에서 입력 검사·분석·통계 실행 |
| `tests/test_csv.py` | 정상·오류 입력, 모델 연결, 파일 보호, CLI 테스트 |
| `examples/csv_demo.py` | 공통 `Prediction`을 사용하는 가상 실행 예제 |

## 4. CSV 입력 규격

```csv
id,text
001,오늘 계획한 일을 끝내서 마음이 가볍다.
002,갑자기 일정이 바뀌어서 어떻게 해야 할지 모르겠다.
```

`id`, `text`는 필수입니다. 모든 셀은 문자열로 읽으므로 `001`, `NA`, `False`가 숫자/결측치/bool로 바뀌지 않습니다. 행 순서, 원문, 추가 컬럼은 유지합니다. 원문 공백을 일괄 제거하거나 잘못된 행을 자동 삭제하지 않습니다.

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

아래는 호출 구조 예시입니다. `input.csv`와 모델 담당 분석기 객체 `analyzer`를 준비한 뒤 사용합니다.

```python
from koemokit.csv_io import read_csv, write_csv
from koemokit.batch import analyze_rows, summarize_results

rows = read_csv("input.csv")
results = analyze_rows(rows, analyzer)
write_csv("results.csv", results)  # 이미 존재하는 출력 파일에는 오류
summary = summarize_results(results)
```

분석기는 `predict(text)`에서 `Prediction(text, label, confidence)` 또는 `label`/`emotion` 키를 가진 딕셔너리를 반환해야 합니다. 원래 입력 컬럼 뒤에 다음 결과 컬럼이 붙습니다.

| 출력 컬럼 | 규칙 |
|---|---|
| `emotion` | 공통 `Prediction.label` 또는 딕셔너리의 `label`/`emotion` 값 |
| `confidence` | 유한한 0~1 숫자 또는 `None`(미제공) |
| `needs_review` | `True`(검토 필요), `False`(검토 불필요로 판정), `None`(미판정) |

`None`을 0점이나 `False`로 바꾸지 않습니다. CSV에는 빈 셀, JSON에는 `null`로 저장합니다. `read_results_csv()`는 `confidence`와 `needs_review`를 원래 자료형으로 복원하며, `read_csv()`는 의도적으로 모든 값을 문자열로 읽습니다.

분석기가 `needs_review`를 명시하면 그 값을 우선 사용합니다. 값이 없을 때만 호출자가 지정한 `review_threshold`로 `confidence < threshold`를 계산합니다. 점수도 없으면 임계값을 주어도 `None`입니다. 기본 임계값은 없습니다.

`labels=[...]`를 전달하면 허용 라벨을 검사합니다. 생략하면 비어 있지 않은 감정명을 허용합니다. 숫자 라벨은 임의로 해석하지 않으므로 모델 담당자의 어댑터에서 감정명으로 변환해야 합니다.

입력에 `emotion`, `confidence`, `needs_review`가 이미 있으면 덮어쓰지 않고 오류를 냅니다. 입력의 `label` 컬럼은 원본 참고 라벨로 보존할 수 있습니다. 예측 딕셔너리의 추가 항목(예: `scores`)은 현재 CSV 결과 규격에 포함하지 않습니다.

배치 처리는 `use_batch=True, batch_size=32`로 명시합니다. 분석기에 `predict_batch(list[str])`가 있어야 하고, 입력 순서대로 같은 개수의 결과를 리스트/튜플로 반환해야 합니다. 반환값에 `text`가 있으면 원문과 일치하는지 검사합니다. `text`가 없는 딕셔너리의 의미상 순서까지 CSV 모듈이 독립적으로 확인할 수는 없습니다.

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

`my_adapter:create_analyzer`는 팀 분석기를 생성하는 함수 경로로 교체할 자리이며 기본 제공 모델이 아닙니다. 인자 없이 호출하여 분석기를 반환하는 함수를 지정합니다. `--factory`는 Python 코드를 import하므로 신뢰하는 로컬 모듈만 지정해야 합니다. 가상 모델로 자동 대체하거나 외부 모델을 자동 다운로드하지 않습니다.

선택 옵션은 `--batch --batch-size 32`, `--review-threshold 0.8`, `--encoding cp949`입니다. `0.8`은 사용법 예시일 뿐 권장 임계값이 아닙니다. 출력 확장자는 `.csv`와 `.json`을 지원합니다.

성공 종료코드는 0, 처리 실패는 2입니다. 기존 출력 파일을 바꾸려면 `--overwrite`가 필요하지만, 입력 파일 자체나 그 하드링크/심볼릭링크를 출력으로 지정하는 것은 금지합니다. 기존 팀 CLI 이름을 덮어쓰지 않도록 `koemokit.csv_cli` 모듈로 제공합니다.

## 8. 저장 안전성과 제한 사항

저장할 내용을 먼저 생성하고 검사한 뒤 같은 폴더의 임시 파일에서 결과를 공개합니다. 기본은 덮어쓰기 금지이며 경쟁 상태에서도 기존 파일을 바꾸지 않습니다. 명시적 `overwrite`는 한 파일만 교체합니다. 상위 폴더는 먼저 만들어야 합니다.

파일시스템이 hard link를 지원하지 않으면 `OSError`를 내며 다른 방식으로 자동 대체하지 않습니다. 여러 파일 전체의 원자적 저장이나 전원 장애에 대한 내구성은 보장하지 않습니다.

원문 보존이 기본이므로 외부 CSV를 Excel에서 열 때 수식처럼 보이는 입력에 주의해야 합니다. `csv_bytes(results, excel_safe=True)`로 작은따옴표를 붙인 표시용 복사본을 만들 수 있지만, 이 파일은 원문 복원용이 아니며 모든 스프레드시트 앱에 대한 보안을 보장하지 않습니다.

## 9. 검증 결과

아래는 코드 커밋 `dcfaa218` 기준의 검증 기록입니다.

| 항목 | 결과 |
|---|---|
| 실행 환경 | Linux / Python 3.13.5 / pytest 9.0.2 |
| 자동 테스트 | 109개 통과: CSV파트 108개 + 기존 공통 형식 테스트 1개 |
| 예제 실행 | 기존 CSV 3행 읽기·검증, 가상 분석기 연결, 통계 계산, CSV/JSON 저장 확인 |
| 추가 확인 대상 | Windows, 실제 팀 Mock 분석기·학습 모델, 실제 웹 화면과의 통합 실행 |

검증 당시 설치와 테스트 명령은 다음과 같습니다.

```bash
python -m pip install --no-deps --no-build-isolation -e .
python -m pytest -q
```

기록된 테스트 결과는 `109 passed in 0.12s`입니다. 의존 패키지를 새로 설치하지 않은 환경에서 확인했으므로, 2절의 전체 설치 과정은 별도 확인이 필요합니다. Python 3.10 문법 파싱은 확인했지만 3.10 런타임에서의 실행 검증은 아닙니다.

이 결과는 CSV 처리와 함수 연결의 동작 테스트이며 AI 감정 분류 정확도를 의미하지 않습니다. 이번 문서 개정은 설명 정리이며 기능 코드 변경이나 새 테스트 실행을 포함하지 않습니다.

## 10. 팀 리뷰 요청 및 후속 작업

| 확인할 규격 | 현재 구현 |
|---|---|
| 결과 컬럼 이름 | `emotion`, `confidence`, `needs_review` |
| 미제공·미판정 값 | Python `None`, CSV 빈 셀, JSON `null` |
| 검토 기준 | 모델의 명시적 검토 여부 우선, 미제공 시 지정된 임계값 적용 |
| 잘못된 입력 | 중복 ID, 빈 필수 값, 기존 결과 컬럼과의 충돌은 오류 |
| 감정 목록 | 함수 인자로 전달하며 모듈에서 고정하지 않음 |

위 규격 검토 후 팀 분석기와 웹 화면을 연결해 동일 CSV의 입력부터 다운로드까지 확인합니다. 입력·결과 행 수, ID·원문·순서 보존, 검토 상태 표현, 웹에 표시한 통계와 저장 파일의 일치를 확인할 예정입니다.

과제 제출 일정과 Git/PR 작업 절차는 팀의 [`getting_started.md`](getting_started.md), [`team_work_guide.md`](team_work_guide.md) 및 수업 공지를 따릅니다.

## 11. 참고 자료 및 작성 도구

- 팀 공통 규격: `docs/team_work_guide.md`, `src/koemokit/schema.py`, 공유된 `id`/`text` 입력 형식
- Python csv 문서: https://docs.python.org/3/library/csv.html
- Python dataclasses 문서: https://docs.python.org/3/library/dataclasses.html
- 작성 보조: ChatGPT(코드 초안·테스트·문서 작성)
