# 실제 모델 실행 환경·평가 데이터 인계

기준 main: `26910dc`의 전체 SHA는 PR 설명에 기록합니다. 이 문서는 2026-10-29의 팀 인계 절차입니다. 모델·API·CSV·UI·평가 지표를 새로 구현하지 않습니다. 웹 UI 담당자는 실제 Factory로 통합 화면을 확인하고, 평가 담당자는 기존 historical 결과의 정답·예측 배열을 평가 함수에 연결합니다.

## 공통 설치와 모델 식별

저장소 루트에서 실행합니다. 프로젝트 지원 범위는 Python 3.10 이상이며, 이번 실제 검증 환경은 **Windows / Python 3.14.3 / CPU**입니다.

```powershell
python -m venv .venv
# 아래 스냅샷은 이번 검증과 같은 Windows/Python 환경용입니다.
.\.venv\Scripts\python.exe -m pip install -r docs/environments/windows-cpu-handoff-20261029.txt
.\.venv\Scripts\python.exe -m pip install -e ".[dev,model]"
```

[의존성 스냅샷](environments/windows-cpu-handoff-20261029.txt)은 torch 2.12.0, transformers 4.57.6, huggingface-hub 0.36.2, tokenizers 0.22.2, safetensors 0.7.0, numpy 2.4.6, pandas 3.0.3, Streamlit 1.66.1, pytest 9.1.1, pyarrow 25.0.1을 기록합니다. torch 실행 버전은 `2.12.0+cpu`입니다. 전체 전이 의존성·wheel 해시 lock은 아니며 다른 OS/Python 조합이나 새 가상환경 재설치는 이번 검증에 포함하지 않았습니다. CPU wheel 선택은 [PyTorch 공식 설치 안내](https://pytorch.org/get-started/locally/)를 따릅니다. 환경이 다르면 실제 패키지·장치 버전을 실행 기록에 남깁니다.

실제 검증용 가상환경은 `include-system-site-packages=true`로 기존 시스템·사용자 패키지를 참조했습니다. 위 명령의 새 가상환경은 기본적으로 분리된 환경이므로, 설치 완료 후 smoke와 패키지 버전을 다시 확인해야 합니다. 새 분리 환경의 설치 성공까지 검증했다고 표시하지 않습니다.

| 식별 항목 | 인계 기준 |
| --- | --- |
| Factory | `koemokit.taxonomy:create_taxonomy_predictor` |
| Hub ID | `edgar1019/aigent-emotion-taxonomy-v2` |
| 고정 Hub revision | `3b54fc9fd521f7fc92f58e814368b35477847554` |
| model version | `klue-roberta-remind-coarse-v2` |
| run fingerprint | `7f383c6802063777140abfa732eee57d8cec8b01eb526f72c152feb20ceb6f3c` |
| model.safetensors SHA-256 | `a41985276024a5bd85fa8f3100701de3e257d699f8ea1d18653ee18314c33ab8` |
| 라벨 버전·ID | `remind-coarse-v2`: 0 분노 / 1 기쁨 / 2 불안 / 3 당황 / 4 슬픔 / 5 무기력 |
| 전처리 | `aigent-5b67b78-nfc-whitespace-sep-128`, max_length 128 |

같은 사용자의 HS01·HS02·선택 HS03이 한 입력입니다. 모델은 발화별 NFC·공백 정규화 후 저장된 tokenizer의 `[SEP]`로 결합합니다. 원래 발화와 결과 메타데이터는 보존합니다. E25·E28→무기력 및 상처 제외 정책을 유지하며 단일 문장 추론은 검증된 공식 입력이 아닙니다.

## 모델 접근 방식 선택

### Hub: 각자 읽기 권한과 본인 계정 인증

모델 소유자가 지원되는 계정·조직 권한으로 팀원의 읽기 접근을 준비한 뒤, 팀원은 본인 계정으로 인증합니다. 담당자의 현재 계정에서 접근이 확인됐다는 사실은 다른 팀원의 접근까지 보장하지 않습니다. 토큰은 저장소·문서·인계 묶음에 넣지 않습니다.

```powershell
.\.venv\Scripts\hf.exe auth login
$env:KOEMOKIT_MODEL_PATH = "edgar1019/aigent-emotion-taxonomy-v2"
$env:KOEMOKIT_MODEL_SOURCE = "hub"
$env:KOEMOKIT_MODEL_REVISION = "3b54fc9fd521f7fc92f58e814368b35477847554"
$env:KOEMOKIT_MODEL_DEVICE = "cpu"
$env:KOEMOKIT_LOCAL_FILES_ONLY = "false"  # 최초 다운로드 시
$env:KOEMOKIT_PREDICTOR_FACTORY = "koemokit.taxonomy:create_taxonomy_predictor"
$env:OMP_NUM_THREADS = "2"
$env:MKL_NUM_THREADS = "2"
```

캐시가 준비된 뒤 네트워크 없이 실행하려면 `KOEMOKIT_LOCAL_FILES_ONLY=true`로 바꿉니다. 이번 인계에서는 고정 revision의 **원격 metadata 접근**과 **이미 존재하는 캐시를 이용한 실제 추론**을 각각 확인했습니다. 가중치를 새로 다운로드하는 흐름은 반복하지 않았습니다. 인증·캐시 관련 설명은 [Hugging Face 공식 인증 문서](https://huggingface.co/docs/huggingface_hub/package_reference/authentication)를 참고합니다.

### 로컬: 허가된 artifact 경로 사용

현재 담당자 컴퓨터의 실제 경로는 Git 밖 인계 폴더의 `LOCAL_SETUP.ps1`에 기록합니다. 다른 컴퓨터에는 그 경로와 파일이 자동 생성되지 않습니다. 권한이 있는 모델 artifact를 확보하고 본인 경로로 바꿉니다. 이 PR과 인계 묶음에는 가중치를 복사하지 않습니다.

```powershell
$env:KOEMOKIT_MODEL_PATH = "C:\models\taxonomy-v2"  # 본인의 실제 경로
$env:KOEMOKIT_MODEL_SOURCE = "local"
$env:KOEMOKIT_LOCAL_FILES_ONLY = "true"
$env:KOEMOKIT_MODEL_DEVICE = "cpu"
Remove-Item Env:KOEMOKIT_MODEL_REVISION -ErrorAction SilentlyContinue
$env:KOEMOKIT_PREDICTOR_FACTORY = "koemokit.taxonomy:create_taxonomy_predictor"
$env:OMP_NUM_THREADS = "2"
$env:MKL_NUM_THREADS = "2"
```

artifact 구조는 `model/config.json`, `model/model.safetensors`, `tokenizer/` 또는 HF 형식 단일 폴더입니다. 상대 경로도 `KOEMOKIT_MODEL_SOURCE=local`을 명시합니다. 로컬 모델에는 Hub revision을 설정하지 않습니다. 로딩이 실패하면 오류를 해결한 뒤 다시 실행하며 Mock으로 자동 전환하지 않습니다.

## 웹 UI 담당자: 실제 Factory와 통합 UI 확인

위 설정 중 하나를 적용한 같은 터미널에서 실행합니다. `KOEMOKIT_PREDICTOR_FACTORY`가 없으면 웹은 기본 Mock을 사용하므로 실제 모델 검증 전에 반드시 지정합니다.

```powershell
New-Item -ItemType Directory -Force evaluation_runs | Out-Null
.\.venv\Scripts\python.exe -X utf8 examples/taxonomy_smoke.py --output evaluation_runs/my_factory_smoke.json
.\.venv\Scripts\python.exe -m streamlit run app/streamlit_app.py --server.address 127.0.0.1 --server.port 8501 --server.maxUploadSize 20
```

보고서 경로는 매번 새 이름을 사용합니다. CSV 대화 분석 탭에 `data/examples/sample_dialogues.csv`를 올리고 다음을 확인합니다.

- 3행 전체의 원래 ID·발화·순서가 보존되고 `is_mock=False`인 실제 모델 정보가 표시됨.
- 결과 표와 감정 분포, CSV/JSON 다운로드가 일치함. confidence는 유한한 0~1 top-1 softmax이며 정확도가 아님.
- 별도 검토 정책이 없으면 `needs_review=None`; 다운로드·화면 재실행으로 재추론하지 않고 기존 결과를 유지함.
- 파일 변경 시 이전 결과를 제거하고, 모델 설정·로딩 오류 시 오류를 표시함.

2026-10-29에는 실제 로컬 Factory로 통합 진입점의 **AppTest 업로드 위젯→3행 분석→CSV/JSON 다운로드 클릭 및 바이트 왕복→동일 세션 모델 1회 로드**를 확인했습니다. 브라우저 파일 선택 대화상자·실제 파일 저장까지의 수동 조작은 별도 확인 대상입니다. Hub 캐시 Factory는 직접 작성한 2/3발화와 웹 공통 처리의 CSV/JSON 왕복을 검증했습니다.

## 평가 담당자: historical_replay 결과 인계

기존 결과를 복사해 Git 밖 `handoff-private-20261029-a/`에 준비했고, 파일 12개를 `KoEmoKit-model-evaluation-handoff-20261029.zip`으로 묶었습니다. 사용자가 지정한 Drive `ossw` 폴더는 확인했습니다. 실제 폴더 URL은 비공개 `manifest.json`에만 기록합니다. **외부 업로드는 Chrome 확장의 로컬 파일 접근 제한으로 미완료**이며 수신 확인도 하지 않았습니다. Drive의 공유 설정 창은 일시 오류를 보여 팀원별 접근 범위를 검증하지 못했습니다. 접근 권한·브라우저 설정을 임의 변경하지 않았습니다. 연결 가능한 업로드 수단 또는 사용자 직접 업로드로 전달한 뒤 팀원의 접근과 수신을 별도로 확인해야 합니다.

| 인계 파일 | 용도 |
| --- | --- |
| `historical_predictions.json` | 2026-10-28에 한 번 생성한 기존 internal Test 4,993건의 정답·실제 예측 쌍, 원본 바이트 유지 |
| `manifest.json` | 각 인계 파일 SHA, 데이터/모델 식별, 용도·검증 범위·공유 상태 |
| `historical_contract_check.json` | 정답·행 순서·라벨 ID·점수·Mock 여부·원문/source/run/가중치 연결 재검사 요약 |
| `local_factory_smoke.json`, `hub_cached_factory_smoke.json` | 직접 작성한 예제에 대한 실제 모델 Factory 검증 |
| `integrated_ui_factory_check.json` | 실제 로컬 Factory를 사용한 통합 UI AppTest 검증 |
| `hub_access_check.json`, `hub_weight_identity_check.json` | 원격 metadata 접근과 캐시 가중치 동일성 검증 |
| `environment.json`, `LOCAL_SETUP.ps1`, `README.md` | 토큰 없는 환경·현재 컴퓨터 설정·수신 후 확인 절차 |
| `validation_results.json` | 전체 테스트·의존성 점검과 미실행 검증 요약 |

historical 파일 SHA-256은 **`87bd011e593bc207bb99a683d0fb47e3a7376c2d5d3f5fabfce8f25c852365a7`**입니다. 전달받은 뒤 먼저 대조합니다.

인계 ZIP SHA-256: `cddd6b7f244347e1bf58d1240c61b632f9c03cbb0cb6f9cc7b02cb29fa801677` (88,398바이트). ZIP 내부 파일의 SHA도 manifest와 대조했습니다.

```powershell
(Get-FileHash -LiteralPath "C:\private-handoff\historical_predictions.json" -Algorithm SHA256).Hash.ToLowerInvariant()
```

상위 계약은 `purpose=historical_replay`, `rows=4993`, `dataset_id`, `source_sha256`, `model`, `binding`, `label_order`, `predictions`입니다. `metrics_computed=false`, `formal_performance_claim=false`, `independence_verified=false`는 원본대로 보존합니다. 결과의 `created_at`은 원래 추론 시각이며 이번 인계 시각으로 바꾸지 않습니다.

각 예측 행은 `prepared_row_number`, `label_true`, `label_true_id`, `label_pred`, `label_pred_id`, `confidence`, `model_id`, `is_mock`, `label_set_version`을 제공합니다. 원문·profile/talk ID·개별 내용 해시는 없습니다. prepared row 번호는 준비된 전체 원문의 위치이므로 1~4,993 연속 번호로 재해석하지 않습니다. private 원문과 행을 다시 연결하는 오류 분석은 권한 있는 모델/데이터 담당자와 별도로 수행합니다.

```python
import json
from pathlib import Path

payload = json.loads(Path(r"C:\private-handoff\historical_predictions.json").read_bytes())
assert payload["purpose"] == "historical_replay"
assert payload["rows"] == len(payload["predictions"]) == 4993
y_true = [row["label_true"] for row in payload["predictions"]]
y_pred = [row["label_pred"] for row in payload["predictions"]]
labels = payload["label_order"]
# 평가 담당자의 지표 함수에 위 배열과 purpose·dataset/model 식별 정보를 전달합니다.
# 이 인계 작업은 지표를 계산하지 않습니다.
```

이번에 원문 58,268건→준비된 48,119건의 정확한 membership과 보관한 4,993개 정답·행 위치·source SHA·run fingerprint·가중치 SHA를 다시 확인했습니다. 동일한 기존 Test 전체를 재추론하거나 원래 행을 임의로 삭제하지 않았습니다. 사용 제한이 있는 데이터에서 유래한 결과이므로 원문이 없더라도 공개 GitHub에 올리지 않습니다. 지표를 계산한다면 **기존 시험셋 재현**으로 표시하며 새 독립 Test 성능이라고 표현하지 않습니다.

## 새 독립 시험 데이터 확보 계획

현재 확보한 공식 Training/Validation은 학습 원문이고, internal Test는 이미 평가 이력이 있습니다. 공식 Validation의 v2 대상 5,633건 중 4,469건이 내부 Train에 쓰였습니다. 기존 35개 공개 예제는 동작·정성 분석용입니다. 현재 인계 가능한 새 독립 시험셋은 **없습니다**.

| 단계 | 담당·산출물 | 승인 조건과 현재 상태 |
| --- | --- | --- |
| 출처 선택 | 모델/데이터 담당이 새 수집 대화 또는 별도 권한이 있는 대화 자료 후보를 목록화 | 출처·수집 시점·사용 조건·학습/선택/이전 평가 미사용 근거 확인. 후보 미확보 |
| 사용 권한·그룹 관리 | 데이터 담당이 이용/보관/팀 내 전달 범위와 비식별 그룹 부여 방식을 private 기록 | 원문 개인정보 최소화, 같은 사용자의 2~3발화, 기준 inventory와 그룹 중복 검사 가능 여부 확인. 미완료 |
| 정답 작성 | 평가 담당자가 기존 가이드로 예측을 보지 않고 대표 라벨 작성·경계 사례 검토 | 6라벨·제외 감정 정책 유지. 새 가이드·새 지표 구현은 이번 인계 범위 밖 |
| 후보 고정 | 데이터 담당이 전체 CSV 바이트 SHA·dataset ID·gold·순서를 고정 | 규모·라벨 분포·마감은 확보 가능량과 라벨링 여력 확인 후 팀에서 결정 |
| 사용 이력·누수 gate | 모델 담당이 private provenance와 reference inventory로 검사 | CSV SHA·candidate fingerprint 결합, 모순/미확인/중복 차단. 이력 근거 미확보 시 independent 실행 금지 |
| 평가 공급 | 모델 담당이 통과한 고정 후보에 실제 모델로 예측, 평가 담당자가 지표 계산 | 독립 시험 결과를 보며 모델·임계값·정답을 반복 최적화하지 않음 |

후보 provenance의 기본 null은 미확인입니다. [양식](../examples/evaluation_candidate_provenance.template.json)과 [평가 절차](evaluation_protocol.md)를 사용하고 CSV 또는 정답 변경 시 provenance·gate를 다시 생성합니다. gate 통과는 제출된 이력 아래의 자격이며 이력의 완전성·사전학습 오염까지 증명하지 않습니다. `independence_verified`를 자동으로 true로 바꾸지 않습니다.

새 자료의 출처·권한·미사용 이력을 확보하지 못하면 정식 독립 평가를 보류하고, 완료 항목은 실행 환경·Factory·historical 결과 공급으로 한정해 보고합니다. 과거 `0.689142` 등 수치를 이번 KoEmoKit의 새 성능으로 옮기지 않습니다.

## 실행 완료와 인계 미완료 구분

| 2026-10-29 검증 | 결과 |
| --- | --- |
| 로컬 Factory smoke | 실제 가중치의 2/3발화·공개 예제 3행 CSV/JSON 왕복 통과 |
| Hub | 고정 revision 원격 metadata 접근, 기존 캐시 실제 추론 통과. 로컬·Hub 가중치 SHA 일치 |
| 통합 UI | 실제 로컬 Factory AppTest의 업로드·3행 분석·두 다운로드·1회 로드 및 결과 보존 통과 |
| historical 재대조 | 기존 4,993건의 계약·정답·행 순서·source/run/가중치 일치, 파일 SHA 불변, 전체 재추론 없음 |
| 전체 pytest | **620 passed in 169.70s**, skip 없음. 실제 학습 모델 opt-in 포함 |
| 의존성 | `pip check` 통과. 스냅샷의 `pip install --dry-run --no-index`가 현재 설치 버전으로 모두 충족 |
| 변경 범위 | 인계 문서·핵심 의존성 스냅샷·README 링크만 변경, `git diff --check` 통과 |

실행 완료: 로컬 실제 Factory, 고정 Hub revision metadata 접근·캐시 실제 추론, 직접 작성한 2/3발화, CSV/JSON 왕복, 통합 UI AppTest, 기존 historical 원문/모델/결과 재대조. 상세 SHA와 집계 결과는 위 인계 파일에 보관합니다.

미완료: 팀원 각자의 Hub 권한·새 환경 설치, 실제 브라우저 수동 업로드/저장, 지정 Drive 폴더로의 업로드·팀원 접근·수신 확인, 새 독립 Test 출처·사용 권한·미사용 이력, 정식 지표 계산. 원문·개인정보·토큰·모델 가중치·historical 예측 원본은 이 PR에 포함하지 않습니다.

추가 설명: [모델 어댑터](taxonomy_adapter.md), [데이터 조사 기록](evaluation_data_audit.md), [평가 프로토콜](evaluation_protocol.md).
