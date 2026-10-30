# CSV파트: 통합 웹 다운로드와 CLI 결과 최종 대조

## 목적과 현재 완료 범위

최종 통합 화면에서 내려받은 CSV·JSON이 같은 입력·모델로 실행한 CLI 결과와 일치하는지 확인합니다. 비교 도구와 테스트는 Python으로 작성했습니다. PR #13의 크기 제한 수정은 공통 결과 로더의 선택적 한도 인수와 대조 도구의 한도 전달을 추가하며, 모델 어댑터와 UI 구현은 유지합니다.

`python -m koemokit.download_check`는 **이미 생성된 파일 다섯 개를 비교하는 도구**입니다. 모델을 실행하거나 브라우저를 조작하지 않으며, 파일이 실제로 어떤 실행에서 생성되었는지는 별도 기록으로 확인해야 합니다.

| 검증 단계 | 이번 확인 |
|---|---|
| 최신 기준 코드 확인 | PR #13 기존 head `533b428ed61ab28b9df0f9702fd2b5e41851e908`의 전체 70개 파일을 Git blob SHA와 대조 후 수정 |
| 기존 웹 업로드·다운로드 처리 함수 회귀 | `tests/test_web_workflow.py` 28개 통과 |
| 파일 대조 도구 | `tests/test_download_check.py` 91개 통과 (크기 제한 회귀 7개 추가) |
| 공통 결과 로더 | `tests/test_dialogue_batch.py` 50개 통과 (한도·기존 옵션·스트림 호환성 11개 추가) |
| 전체 회귀 테스트 | 718개 통과, 모델 관련 4개 생략. Streamlit 내부 pandas 경고 18건 |
| CLI와 웹 처리 함수 결과 대조 | 공통 Mock으로 UTF-8/BOM·CP949, 단건·배치 × CSV·JSON 확인 |
| 기존 공개 예제 3행 | 초기 PR에서 네 CLI 경로와 `analyze_dialogue_upload()` 비교 통과. 이번 별도 예제 재실행 범위에는 포함하지 않음 |
| 실제 브라우저 파일 선택·버튼·다운로드 클릭 | 이번 실행에서는 확인하지 않음 |
| 실제 학습 모델로 최종 통합 화면 실행 | 이번 실행에서는 확인하지 않음 |
| 패키지 설치 | 기존 가상환경을 사용하고 검증 소스의 `src`를 `PYTHONPATH`로 지정 |

크기 제한 수정의 재검증 환경은 **Windows / Python 3.11.9 / pytest 9.1.1**입니다. 집중 테스트 세 파일은 **169 passed in 30.53s**입니다. 원본 20,883,216바이트에서 예측·메타데이터를 추가한 결과 CSV 21,486,483바이트(10,400행)로 기존 실패를 재현한 뒤 수정 후 성공과 보고서 생성을 확인했습니다. 신규 경계 테스트는 18개입니다. 각 파일 역할의 64 MiB 초과 및 원본 20 MiB 초과 시 실패 종료와 보고서 미생성도 확인했습니다.

전체 테스트는 **718 passed, 4 skipped, 18 warnings in 207.16s**입니다. `torch`·`transformers` 미설치로 체크포인트 테스트 3개, 학습 가중치 경로 미지정으로 실모델 테스트 1개가 생략됐습니다. 경고는 기존 Streamlit 내부의 pandas API 사용에서 발생했습니다. 이번 실행의 범위·명령·크기 및 결과는 [JSON 기록](verification/csv_size_limit_20261029.json)과 [텍스트 기록](verification/csv_size_limit_20261029.txt)에 보관합니다.

초기 PR 작성 시 Linux의 집중 테스트 112개 기록은 `docs/verification/csv_final_check_20261029.*`에 과거 실행 기록으로 보존합니다. 기존 PR #7의 실모델 검증도 별도 과거 기록입니다. 이번 합성 데이터 검증은 실제 학습 모델·브라우저 수행의 증거로 사용하지 않습니다.

## 대조 규칙

입력은 같은 사용자의 대화 CSV(`id,hs01,hs02`, 선택 `hs03`)입니다. 원본 뒤에 `emotion,confidence,needs_review,model_id,is_mock,label_set_version` 여섯 결과 컬럼이 있어야 합니다.

- 원문, ID, 추가 컬럼, 선택 발화의 누락·빈 셀, 행 수와 순서를 대조합니다. CSV 결과의 컬럼 순서도 검사합니다.
- 감정, 검토 여부, 모델 식별자와 라벨 버전은 같아야 합니다. 점수는 반올림 전 값을 절대 오차 `1e-6`으로 비교합니다.
- `None`과 `False`를 구분합니다. 미판정을 검토 불필요로 바꾸면 통과하지 않습니다.
- JSON의 전체 개수·감정별 개수와 비율·검토 상태 통계를 결과 행에서 다시 계산합니다. CLI는 0건인 감정을 생략하고 웹은 포함할 수 있으므로, 감정 목록 순서나 0건 항목 유무만으로 실패시키지 않습니다.
- 결과 여섯 컬럼 누락, 중복 JSON 키, 잘못된 bool·점수·라벨, 결과 파일 혼용을 거부합니다.
- 기본 모드는 `is_mock=False` 표시와 점수·모델 정보가 있는 결과만 비교합니다. Mock 시험은 `--allow-mock`을 명시해야 하며 결과를 실제 모델 실행으로 기록하지 않습니다.
- 입력·결과 원본은 변경하지 않습니다. 기존 보고서는 덮어쓰지 않으며, 비교 도중 파일 내용이 달라지면 성공 보고서를 만들지 않습니다. 파일 잠금이나 변조 방지 서명을 제공하는 도구는 아닙니다.

보고서에는 원문·사용자 ID·로컬 파일 경로를 넣지 않고, 행 수와 파일 SHA-256 및 검증 범위만 기록합니다. `reported_model_type`은 파일의 자기신고 필드입니다. `is_mock=False`만으로 학습 가중치의 사용을 증명할 수 없습니다.

## 실제 모델·최종 UI에서 재현할 절차

### 1. 같은 모델 설정으로 CLI 기준 결과 준비

[실제 모델 연결 검증](model_integration_check.md)과 [모델 설정](taxonomy_adapter.md)의 설치·모델 접근 조건을 먼저 충족해야 합니다. Windows PowerShell 예시이며, 가상환경 Python을 사용합니다. 출력 폴더는 아직 존재하지 않는 이름을 선택합니다.

```powershell
$check = Join-Path $env:TEMP "koemokit-web-final-001"
.\.venv\Scripts\python.exe examples/verify_dialogue_integration.py --factory koemokit.taxonomy:create_taxonomy_predictor --output-dir $check
```

기존 실행기가 저장한 `input.csv`, `batch.csv`, `batch.json`을 비교 기준으로 사용합니다. `verification_report.json`의 성공 여부와 모델 정보도 확인합니다. 모델 revision 또는 로컬 가중치 해시, 관련 환경 설정을 CLI와 웹에서 동일하게 유지합니다. 인증 토큰은 명령문·문서·스크린샷에 포함하지 않습니다.

### 2. 통합 화면에서 같은 입력을 업로드하고 다운로드

모델 설정과 가상환경이 같은 터미널에서 실행합니다.

```powershell
$env:KOEMOKIT_PREDICTOR_FACTORY = "koemokit.taxonomy:create_taxonomy_predictor"
.\.venv\Scripts\python.exe -m streamlit run app/streamlit_app.py --server.address 127.0.0.1 --server.port 8501 --server.maxUploadSize 20
```

CSV 대화 분석 탭에서 **위 실행 폴더의 `input.csv` 자체**를 올립니다. 화면의 결과 유형과 모델을 확인하고, 두 다운로드 버튼으로 받은 파일을 같은 폴더에 각각 `web.csv`, `web.json`으로 저장합니다. 엑셀에서 열어 다시 저장하면 ID·형식 등이 달라질 수 있으므로 원본 다운로드를 그대로 사용합니다.

화면에서 행 수·감정·모델 표시와 통계를 확인합니다. 화면의 점수는 반올림된 표시이고, 자동 대조는 파일의 원래 점수를 기준으로 합니다. 단일 문장 탭은 준비 중인 기존 상태를 유지합니다.

### 3. 파일 대조 보고서 생성

웹 서버는 유지하고 다른 터미널에서 프로젝트 루트로 이동합니다. `$check`를 같은 경로로 다시 설정한 뒤 실행합니다.

```powershell
$check = Join-Path $env:TEMP "koemokit-web-final-001"
.\.venv\Scripts\python.exe -m koemokit.download_check --input "$check\input.csv" --cli-csv "$check\batch.csv" --cli-json "$check\batch.json" --web-csv "$check\web.csv" --web-json "$check\web.json" --report "$check\web_comparison.json"
```

실제 모델 검증에서는 `--allow-mock`을 붙이지 않습니다. 원본이 CP949라면 `--input-encoding cp949`를 지정합니다. 성공 종료코드는 0, 실패는 2입니다. 실패한 실행에서는 새 성공 보고서가 생성되지 않습니다. 원본 CSV는 최대 **20 MiB**, 각 결과 CSV·JSON은 최대 **64 MiB**입니다. 결과 CSV의 원문 검사와 자료형 복원에도 동일한 64 MiB 제한이 적용됩니다. CSV 행 수 제한은 기존 100,000행이며, 한도와 같은 크기는 허용하고 초과한 파일은 거부합니다.

윤서님은 명령 직후 종료코드를 확인하고 보고서를 읽으면 됩니다. 보고서 경로는 실행마다 새 이름을 사용합니다.

```powershell
$LASTEXITCODE  # 0이면 파일 대조 통과, 2이면 실패
Get-Content -Raw -Encoding utf8 "$check\web_comparison.json" | ConvertFrom-Json | Format-List
```

`status=passed`, `rows`와 `sha256`의 다섯 파일 항목을 확인합니다. 파일을 바꿨다면 새 보고서 경로로 다시 대조합니다. 기존 성공 보고서는 실패한 재실행에서도 보존되므로, 파일이 존재한다는 사실만으로 최신 실행의 성공을 판단하지 않습니다.

### 4. 사람이 확인한 항목 별도 기록

아래 항목은 아직 완료된 것으로 채우지 않습니다. 실제 수행 후에만 기록합니다.

| 항목 | 실제 수행 후 작성 |
|---|---|
| 확인 날짜·main 커밋·실행 환경 | 미확인 |
| 모델 ID·revision 또는 가중치 해시 | 미확인 |
| 통합 진입점의 파일 선택·분석·CSV/JSON 다운로드 클릭 | 미확인 |
| 화면과 결과 파일의 행 수·감정·모델 정보·통계 | 미확인 |
| 입력 변경 시 이전 결과 초기화, 실패 시 Mock 자동 대체 없음 | 미확인 |
| 자동 대조 보고서와 화면 캡처 | 미확인 |

비교 보고서의 `browser_actions_verified=false`, `model_weights_verified=false`는 **도구 자체가 검증하지 않는 항목**을 뜻합니다. 파일 비교 성공을 근거로 자동으로 true로 바꾸지 않습니다. 수동 확인 기록과 모델 출처·실행 기록을 함께 제출해야 전체 범위를 설명할 수 있습니다. 이 절차는 데이터 연동 검증이지 독립 시험 데이터의 정확도 평가가 아닙니다.

## 테스트 재실행과 변경 범위

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
.\.venv\Scripts\python.exe -m pytest -q tests/test_web_workflow.py tests/test_download_check.py tests/test_dialogue_batch.py
.\.venv\Scripts\python.exe -m pytest -q -ra
```

`test_download_check.py`의 실제 프로세스 테스트는 기존 `koemokit.csv_cli`를 실행하고 `analyze_dialogue_upload()`가 생성한 파일과 비교합니다. 브라우저 다운로드를 가장한 수동 검증으로 기록하지 않습니다. `is_mock=False` 등 자료형 검사에 사용하는 합성 fixture도 실제 모델 가중치를 사용하지 않습니다.

크기 제한 수정에서는 공통 `read_dialogue_results_csv()`에 선택적 키워드 인수 `max_bytes`를 추가했습니다. 기본값은 기존 20 MiB이고 기존 호출 방식은 유지됩니다. 다운로드 대조 도구만 64 MiB를 명시하여 예측·모델 정보 추가로 커진 정상 결과도 읽습니다. UI·모델 추론 구현은 유지합니다. 실제 모델·브라우저 검증은 위 수동 확인표에 별도 기록합니다.

## 2026-10-30 통합 웹 UI 실제 모델 수동 검증 기록

- **검증 날짜:** 2026-10-30
- **검증 환경:** Windows, PowerShell, Python 가상환경(`.venv`), Streamlit, CPU
- **검증 대상:** `app/streamlit_app.py`
- **모델:** `koemokit-team/aigent-emotion-taxonomy-v2`
- **모델 리비전:** `3b54fc9fd521f7fc92f58e814368b35477847554`
- **분석기 Factory:** `koemokit.taxonomy:create_taxonomy_predictor`
- **검증 입력:** `input.csv` (3행)

### 검증 결과

| 검증 항목 | 결과 |
|---|---|
| Hugging Face 모델 접근 및 실제 모델 실행 | 통과 |
| CLI 실제 모델 분석 | 통과 (3행) |
| 통합 Streamlit 웹 실행 | 통과 |
| CSV 파일 업로드 및 실제 모델 분석 | 통과 (3행) |
| CSV·JSON 결과 다운로드 | 통과 |
| CLI·웹 다운로드 파일 대조 | 통과 (`status=passed`, 종료코드 `0`) |
| 입력 변경 시 기존 결과 및 다운로드 초기화 | 통과 |
| 잘못된 인코딩 선택 시 오류 표시 | 통과 |
| 단일 문장 분석 탭 입력창·버튼 비활성화 | 통과 |
| 잘못된 분석기 설정 시 오류 표시 | 통과 |
| 잘못된 분석기 설정 시 Mock 자동 전환 방지 | 통과 |
| 실제 모델 추론 중 예외 발생 처리 | 미검증 |

### 검증 결과 요약

실제 모델을 이용해 CLI와 통합 웹 UI에서 동일한 CSV 입력 3행을 분석했습니다. 웹에서 내려받은 CSV·JSON 파일을 CLI 결과와 대조한 결과, `koemokit.download_check`의 종료코드가 `0`이고 `web_comparison.json`의 `status`가 `passed`로 확인되었습니다.

또한 브라우저에서 입력 변경에 따른 결과 초기화, 잘못된 인코딩 오류 표시, 단일 문장 분석 기능 비활성화 및 잘못된 분석기 설정 시 오류 처리를 확인했습니다.

본 검증은 실제 모델 연동 및 CLI·웹 결과 일치 여부를 확인한 것으로, 모델의 예측 정확도나 성능을 평가한 것은 아닙니다.

- **검증 커밋:** `be4db41476a06e1f59ed0cf0ebb8364d64717dfb`
- **Python 버전:** `3.13.3`
- **실제 설치 패키지 버전:**
  - Streamlit: `1.66.1`
  - PyTorch: `2.15.0`
  - Transformers: `4.57.6`
  - Hugging Face Hub: `0.36.2`

### 검증 결과 JSON 파일

2026-10-30 통합 웹 UI 검증에서 생성한 CLI·웹 다운로드 비교 결과 파일입니다.

- [web_comparison_20261030.json](verification/web_comparison_20261030.json)
- 검증 결과: `passed`
- 비교 행 수: 3행
- 모델 유형: `real`
- Mock 허용: `false`