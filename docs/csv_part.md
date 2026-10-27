# CSV파트: 입력·모델 연결·통계 사용 안내

이 문서는 CSV파트의 제안 규격과 실행 방법입니다. 기존 `schema.py`, 모델 담당 코드,
웹 화면, 라이선스, 학습 데이터는 변경하지 않습니다. 감정 목록과 검토 임계값은
팀 합의 전까지 이 모듈이 확정하지 않습니다.

## 1. 구현 범위와 아직 확인하지 않은 것

구현: CSV 입출력, 입력 검사, 통계, 공통 Prediction 연결, 명시적 배치 처리,
CSV/JSON 다운로드용 데이터, CSV 전용 CLI, 단위·통합 테스트.

실제 학습 모델/팀 Mock 분석기와 실제 Streamlit 화면은 아직 제공되지 않아
그 조합의 실행은 검증하지 않았습니다. 테스트는 계약 검증용 분석기를 사용합니다.
아래 데모의 점수와 감정은 가상 값이며 모델 정확도 근거로 사용할 수 없습니다.

## 2. 실행

팀 저장소의 기존 설치 방식을 사용합니다.

```bash
python -m pip install -e ".[dev]"
python -m pytest
python -m koemokit.csv_cli validate data/examples/sample_sentences.csv
python examples/csv_demo.py
```

데모는 임시 폴더를 새로 만들고 저장 경로를 출력합니다. 같은 명령을 다시 실행해도
기존 파일을 덮어쓰지 않습니다. CSV 모듈 자체는 Python 표준 라이브러리만 사용합니다.
팀 전체 설치는 기존 pyproject.toml의 pandas/streamlit/pytest 설정을 따릅니다.

## 3. 파일 구성

| 파일 | 역할 |
|---|---|
| `src/koemokit/csv_io.py` | 읽기, 입력 검사, 다운로드 bytes, 파일 저장 |
| `src/koemokit/batch.py` | Prediction 변환, 분석, 통계, 결과 복원 |
| `src/koemokit/csv_cli.py` | 명령줄 진입점 |
| `tests/test_csv.py` | 정상·오류·모델 연결·CLI 테스트 |
| `examples/csv_demo.py` | 공통 Prediction을 사용하는 가상 예제 |

## 4. 입력 규격

```csv
id,text
001,오늘 계획한 일을 끝내서 마음이 가볍다.
002,갑자기 일정이 바뀌어서 어떻게 해야 할지 모르겠다.
```

`id`, `text`는 필수입니다. 모든 셀은 문자열로 읽으므로 `001`, `NA`, `False`가
숫자/결측치/bool로 바뀌지 않습니다. 행 순서, 원문, 추가 컬럼은 유지합니다.
입력 원문에 공백을 일괄 제거하거나 잘못된 행을 자동 삭제하지 않습니다.

현재 기본 정책(팀 리뷰 후 조정 가능):
- 중복 컬럼명, 필수 컬럼 누락, 빈 id/text, 중복 id, 컬럼 수 불일치는 오류입니다.
- id 앞뒤 공백은 오류입니다. text 앞뒤 공백과 인용된 줄바꿈은 보존합니다.
- 완전히 빈 물리적 줄은 형식상 공백으로 무시합니다. `,`처럼 셀이 있는 빈 행은 오류입니다.
- UTF-8/BOM을 기본으로 읽습니다. CP949는 `encoding="cp949"`를 명시합니다.
- 20 MiB / 100,000개 데이터 행 제한입니다. API 인자로 변경할 수 있습니다.
- 파이썬 csv 파서의 필드 크기 제한도 적용되며, 초과하면 오류입니다.
- 읽기/검사의 `require_unique_ids=False`는 중복 ID를 허용하지만,
  분석 파이프라인은 결과 추적을 위해 고유 ID를 요구합니다.
- XLSX, 자동 인코딩 추측, 세미콜론 CSV는 지원하지 않습니다.

## 5. 공통 모델 연결

```python
from koemokit.csv_io import read_csv, write_csv
from koemokit.batch import analyze_rows, summarize_results

rows = read_csv("input.csv")
# analyzer는 모델 담당자가 제공한 분석기 객체입니다.
results = analyze_rows(rows, analyzer)
write_csv("results.csv", results)  # 이미 존재하는 파일에는 오류
summary = summarize_results(results)
```

지원: `Prediction(text, label, confidence)` 또는 `label`/`emotion` 키를 가진 dict.
입력의 추가 컬럼 뒤에 다음 결과 컬럼이 붙습니다.

| 출력 컬럼 | 규칙 |
|---|---|
| emotion | 공통 Prediction의 label을 복사 |
| confidence | 유한한 0~1 숫자 또는 None(미제공) |
| needs_review | True / False / None(아직 판정하지 않음) |

`None`을 0점이나 False로 바꾸지 않습니다. CSV에는 빈 셀, JSON에는 null로 저장합니다.
`read_results_csv()`로 읽으면 confidence와 needs_review만 원래 자료형으로 복원됩니다.
`read_csv()`는 의도적으로 모든 값을 문자열로 읽습니다.

모델이 `needs_review`를 주면 그 값을 우선 사용합니다. 값이 없을 때에만 호출자가
명시한 `review_threshold`로 `confidence < threshold`를 계산합니다. 점수도 없으면
임계값을 주어도 None입니다. 기본 임계값을 임의로 정하지 않습니다.

`labels=[...]`를 명시하면 허용 라벨을 검사합니다. 생략하면 비어 있지 않은 감정명을
허용합니다. 숫자 라벨은 임의 해석하지 않으며 모델 담당자의 어댑터에서 변환해야 합니다.
입력에 emotion/confidence/needs_review가 이미 있으면 덮어쓰지 않고 오류를 냅니다.
`label`이라는 입력 컬럼은 원본 참고 라벨로 그대로 보존할 수 있습니다.
예측 dict의 추가 항목(예: scores)은 이 CSV 규격에 포함하지 않습니다.

배치 사용은 `use_batch=True, batch_size=32`로 명시합니다. 분석기에
`predict_batch(list[str])`가 있어야 하고 입력 순서대로 같은 개수의 리스트/튜플을
반환해야 합니다. 반환값에 text가 있으면 원문과 일치하는지 검사합니다.
text 없는 dict의 의미상 순서까지 CSV 모듈이 독립적으로 증명할 수는 없습니다.
모델 호출/결과 검증 실패 시 부분 결과를 저장하지 않고 오류를 반환합니다.

## 6. 통계와 웹 연결

`emotion_statistics()`의 ratio는 **0~1**입니다. 웹에서 백분율로 표시할 때 100을
곱합니다. 4/10은 0.4입니다. 지정한 라벨 중 0건인 감정도 포함할 수 있습니다.
이는 정답과 비교하는 Accuracy/Macro-F1이 아니라 단순한 예측 분포 통계입니다.

`summarize_results()`는 전체 개수, 감정 분포, review의 required/not_required/unknown
개수를 반환합니다. 미판정 문장을 '검토 불필요'로 합산하지 않습니다.

```python
from koemokit.csv_io import read_csv, csv_bytes
from koemokit.batch import analyze_rows, summarize_results, results_json_bytes

# uploaded_file과 analyzer는 웹 담당 코드에서 전달합니다.
rows = read_csv(uploaded_file)
results = analyze_rows(rows, analyzer)
table = results                       # 필요하면 pd.DataFrame(table)
summary = summarize_results(results)
csv_download = csv_bytes(results)     # st.download_button의 data
json_download = results_json_bytes(results)
```

seek 가능한 업로드 파일은 처음부터 읽고 원래 읽기 위치로 돌려놓습니다. 파일을 닫지
않으며 재실행 때 반복해서 읽을 수 있습니다. seek 불가능한 스트림은 현재 위치부터 읽습니다.
이 예제는 Streamlit 화면 구현/실제 브라우저 테스트 완료를 뜻하지 않습니다.

## 7. CLI

```bash
python -m koemokit.csv_cli validate input.csv
python -m koemokit.csv_cli summarize results.csv
python -m koemokit.csv_cli analyze input.csv --factory my_adapter:create_analyzer --output results.csv
```

`my_adapter:create_analyzer`는 **팀 분석기 팩토리로 교체할 자리**이며 저장소에 기본
제공되는 모델이 아닙니다. 호출 시 인자 없이 분석기를 생성하는 함수를 지정합니다.
`--factory`는 파이썬 코드를 import하므로 신뢰하는 로컬 모듈만 지정하세요.
가상 모델로 조용히 대체하거나 외부 모델을 자동 다운로드하지 않습니다.

선택: `--batch --batch-size 32`, `--review-threshold 0.8`, `--encoding cp949`.
0.8은 사용법 예시일 뿐 권장 임계값이 아닙니다. `.json` 출력도 지원합니다.
실패 종료코드 2, 성공 0입니다. 기존 출력 파일을 바꾸려면 `--overwrite`가 필요하지만,
입력 파일 자체나 그 하드링크/심볼릭링크를 출력으로 지정하는 것은 금지합니다.
기존 팀 CLI 이름을 덮어쓰지 않도록 `koemokit.csv_cli` 모듈로 제공합니다.

## 8. 저장 안전성과 한계

직렬화를 먼저 완료한 뒤 같은 폴더의 임시 파일에서 결과를 공개합니다.
기본은 덮어쓰기 금지이며 경쟁 상태에서도 기존 파일을 바꾸지 않습니다.
명시적 overwrite는 한 파일만 교체합니다. 상위 폴더는 먼저 만들어야 합니다.
파일시스템이 hard link를 지원하지 않으면 OSError를 내며 불안전한 방식으로 대체하지 않습니다.
여러 파일 전체의 원자적 저장이나 전원 장애에 대한 내구성을 보장하지는 않습니다.

원문 보존이 기본이므로 외부 CSV를 Excel에서 열 때 수식처럼 보이는 입력에 주의하세요.
`csv_bytes(results, excel_safe=True)`로 작은따옴표를 붙인 표시용 복사본을 만들 수 있지만,
이는 원문 왕복용이 아니며 모든 스프레드시트 앱에 대한 보안 보장은 아닙니다.

## 9. PR 리뷰 및 과제 이력

검토할 것: 위 입력 정책, 출력 이름 emotion, None 표현, 임계값 우선순위.
기존 shared Prediction/pyproject/UI를 변경하지 않아 다른 역할의 작업을 덮어쓰지 않습니다.
실제 모델과 웹 코드가 제공되면 동일 CSV로 끝까지 연결하는 통합 확인은 추가로 필요합니다.

PDF 과제 안내 3쪽: 본인 commit 없는 팀원 0점, 마감 이후 저장소 수정 금지.
4쪽: main만 채점, 각 팀원의 작업 이력과 PR/리뷰 필요.
GitHub 연결 도구로 생성한 commit/PR과 본인 PC에서 실행한 `git push`는 동일 작업이 아닙니다.
최종 제출자는 코드를 직접 실행·이해하고, 실제 수정/검증 내역을 본인 계정으로 남겨 주세요.
이번 자료만으로 과제 점수나 이력 인정 여부를 보장하지 않습니다.

## 10. 참고 및 작성 지원

- 팀의 `docs/team_work_guide.md`, `src/koemokit/schema.py`, 조장 메시지의 id/text 규격.
- Python csv 문서: https://docs.python.org/3/library/csv.html
- Python dataclasses 문서: https://docs.python.org/3/library/dataclasses.html
- 코드 초안·테스트·문서 작성에 ChatGPT 지원을 사용했습니다. 사용자의 PC에서 테스트했다고
  주장하지 않으며, PR 설명의 검증 환경과 미검증 항목을 확인해야 합니다.
