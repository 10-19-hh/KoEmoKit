# 평가 데이터 검증·실제 예측 공급 절차

이 작업은 데이터의 출처·분할·모델 연결과 실제 예측 공급을 담당합니다. 라벨 의미·35개 공개 예제·Accuracy/Macro-F1/Confusion Matrix·오류 분석은 평가 담당 영역으로 유지합니다. 기존 API·CSV/CLI·UI·모델 어댑터는 재구현하지 않습니다.

## 현재 결론

- 기존 AI Hub 원문과 taxonomy-v2의 비공개 분할 명세를 확보해 실제 모델의 학습 provenance와 연결했습니다. 원문·정답·정확한 분할 일치를 검사할 수 있습니다.
- 복원한 internal Test는 **과거 실험의 재현 대상**입니다. 모델·라벨 정책·임계값 선택 과정 전체에 대한 미사용 이력은 확보하지 못했으며 새 독립 Test라고 주장하지 않습니다.
- 공식 Validation에는 현재 모델의 학습에 사용된 레코드가 포함되어 있습니다. 공식 Validation 전체를 독립 평가셋으로 사용하지 않습니다.
- 실제 조사 수치·파일 해시·검증 결과는 [평가 데이터 조사 기록](evaluation_data_audit.md)을 참고합니다. 과거 `0.689142`를 현재 KoEmoKit 성능으로 사용하지 않습니다.

## 출처와 고정 기준

기준 코드: [Aigent commit 5b67b78197f68e38c403cb2fad48ea87d537f537](https://github.com/musicmalgon/Aigent/tree/5b67b78197f68e38c403cb2fad48ea87d537f537).

| 근거 | 확인할 내용 |
| --- | --- |
| [emotion_dataset.py](https://github.com/musicmalgon/Aigent/blob/5b67b78197f68e38c403cb2fad48ea87d537f537/services/ai/src/remind_ai/data/emotion_dataset.py) | 공식 두 JSON 로드, HS01·HS02·선택 HS03, profile/talk 키, NFC·공백 정규화 |
| [emotion_label_policy_v2.json](https://github.com/musicmalgon/Aigent/blob/5b67b78197f68e38c403cb2fad48ea87d537f537/services/ai/config/emotion_label_policy_v2.json) / [매핑](https://github.com/musicmalgon/Aigent/blob/5b67b78197f68e38c403cb2fad48ea87d537f537/services/ai/config/emotion_label_mapping.json) | 상처 제외, E25·E28→무기력, 고정 6라벨 |
| [group_split.py](https://github.com/musicmalgon/Aigent/blob/5b67b78197f68e38c403cb2fad48ea87d537f537/services/ai/src/remind_ai/data/group_split.py) | profile 그룹 분할, 후보별 클래스 분포 점검, 중복 검사 |
| [private_split_assignment.py](https://github.com/musicmalgon/Aigent/blob/5b67b78197f68e38c403cb2fad48ea87d537f537/services/ai/src/remind_ai/data/private_split_assignment.py) | 정확한 비공개 분할 명세와 원문 내용 해시 연결 |
| [train_transformer_baseline.py](https://github.com/musicmalgon/Aigent/blob/5b67b78197f68e38c403cb2fad48ea87d537f537/services/ai/scripts/train_transformer_baseline.py) | 공식 Train+Validation 통합, 기존 TF-IDF v2 명세 재사용, run fingerprint |
| [transformer_trainer.py](https://github.com/musicmalgon/Aigent/blob/5b67b78197f68e38c403cb2fad48ea87d537f537/services/ai/src/remind_ai/training/transformer_trainer.py) | 내부 validation 기준 best epoch 선택·복원, 선택 완료 후 test 호출 |

현재 loader는 **annotation_revision=None인 결정적 v2 매핑**만 지원합니다. fine code→기존 매핑→정책 적용 표를 `_eval_label_mapping.py`에 고정했습니다. 의미적 라벨 기준을 새로 정의하지 않습니다. 검토 annotation overlay가 있는 학습 provenance는 조용히 무시하지 않고 거부합니다.

## 검사 범위와 한계

1. `split_assignment.json`의 private/shareable/version/라벨·partition·정확한 레코드 키를 검사합니다.
2. 명세 레코드를 Aigent 방식으로 정렬·직렬화하여 `exact_split_sha256`을 계산하고 `trainer_state.json.checkpoint_provenance`와 비교합니다. 그 provenance의 SHA-256은 배포 모델 config의 `remind_run_fingerprint`와 일치해야 합니다. 라벨 양방향 매핑·순서·seed도 확인합니다. 실제 예측 시에는 기준 model config 옆의 `model.safetensors`와 로드한 로컬/Hub 가중치의 SHA-256도 같아야 합니다. 같은 fingerprint를 가진 다른 가중치로의 대체를 허용하지 않습니다.
3. 두 원문 JSON을 같은 정책으로 준비해 모든 명세 레코드의 `(official_split, profile_id, talk_id, normalized_text_sha256)`와 정답이 일대일로 일치하는지 확인합니다. 누락·추가·내용 변경·정답 불일치는 실패합니다. 새로운 random split을 만들거나 행을 임의 삭제하지 않습니다.
4. partition 사이의 profile ID, `(profile_id,talk_id)`, 정규화 내용 해시, 대화 전체·개별 발화 중복을 각각 집계합니다. raw talk ID만의 교집합은 별도 참고값입니다.
5. 대화 키가 반복되어도 내용이 다른 경우를 별도로 집계합니다. 과거 시험셋 재현에서는 원래 행을 보존합니다. 중복을 제거하면 원래 모집단과 달라집니다.

비공개 split의 최상위 13개 필드는 기준 커밋의 `private_split_assignment.py` 형식과 일치해야 합니다. `random_state`, `candidate_count`, `candidate_seed`, `evaluated_candidate_count`는 정수(bool 제외), `balance_score`는 유한한 비음수, `fallback_used`는 bool이어야 합니다. `group_split.py`의 후보 검색 범위(초기 200~1,000개, 필요 시 1,000개까지 확장)와 seed·평가 개수·fallback의 일관성을 확인하고, membership으로 클래스 분포·분할 크기·누락 클래스의 balance score를 재계산합니다(소수 12자리, 허용 오차 1e-12).

모델 state/provenance에 위 선택 메타데이터가 실제 기록되어 있으면 명세와 모순되는 값을 거부합니다. 현재 실제 checkpoint는 `split_random_state`만 기록하므로 나머지 선택 필드를 모델 provenance의 필수 항목으로 만들지 않습니다. 정확한 membership fingerprint와 모델 run fingerprint 검증은 그대로 유지하지만, 그것이 미기록된 후보 검색 이력까지 증명하는 것은 아닙니다.

원문 없는 metadata-only 검사에서는 대화·개별 발화 정규화 중복을 **null(미검사)**로 표시합니다. 0으로 대체하지 않습니다. 전체 대화 중복이 0이어도 개별 발화·유사 문장·동일 실제 사람의 중복이 없다는 뜻은 아닙니다. profile ID가 실제 개인을 식별하는지 별도로 입증하지 못했습니다.

학습 코드의 한 실행에서 test를 마지막에 호출했다는 사실은 여러 실험 사이의 test 미사용을 증명하지 않습니다. 과거 test 출력·모델 비교·라벨 정책 변경 이후의 선택 이력과 별도 사전학습 오염까지 이 도구가 복원하지는 않습니다. `independence_verified`는 자동으로 true가 되지 않습니다.

## 설치와 로컬 경로

```powershell
python -m pip install -e ".[dev,model]"
New-Item -ItemType Directory -Force evaluation_runs | Out-Null

# 아래 경로는 본인이 접근 가능한 실제 로컬 경로로 바꿉니다.
$trainJson = "C:\private-data\label\Training.json"
$validationJson = "C:\private-data\label\Validation.json"
$assignment = "C:\private-models\tfidf-v2\private\split_assignment.json"
$trainerState = "C:\private-models\taxonomy-v2\checkpoints\best\trainer_state.json"
$modelConfig = "C:\private-models\taxonomy-v2\model\config.json"
```

원문은 AI Hub에서 이용 권한이 있는 사람이 직접 확보합니다. 이 도구는 원문 다운로드·압축 해제·공개 배포를 하지 않습니다. `evaluation_runs/`, `evaluation-private/`는 Git에서 제외됩니다. 출력 부모 폴더는 미리 만들며 기존 출력은 덮어쓰지 않습니다. 다른 출력 위치를 사용할 때도 private 결과를 Git에 추가하지 않습니다.

### 원문·분할 검증

```powershell
python examples/prepare_evaluation.py --train-json $trainJson --validation-json $validationJson --split-assignment $assignment --trainer-state $trainerState --model-config $modelConfig --output evaluation_runs/source_audit.json
```

원문 접근이 없는 환경에서는 `--train-json`, `--validation-json`을 모두 생략할 수 있습니다. 이때 보고서는 metadata-only이며 실제 예측 실행과 독립 Test 허용에는 사용할 수 없습니다. 기준 safetensors가 없는 경우에도 metadata 점검은 가능하지만 실제 예측 공급은 차단됩니다. 현재 평가 실행기는 기존 어댑터의 단일 `model.safetensors` 배포본을 대상으로 하며 sharded 모델은 지원하지 않습니다.

### 과거 internal Test의 예측 재현

```powershell
$env:KOEMOKIT_MODEL_PATH = "C:\private-models\taxonomy-v2"
$env:KOEMOKIT_MODEL_SOURCE = "local"
$env:KOEMOKIT_LOCAL_FILES_ONLY = "true"
Remove-Item Env:KOEMOKIT_MODEL_REVISION -ErrorAction SilentlyContinue
python examples/predict_evaluation.py --purpose historical_replay --train-json $trainJson --validation-json $validationJson --split-assignment $assignment --trainer-state $trainerState --model-config $modelConfig --output evaluation_runs/historical_predictions.json
```

실제 `TaxonomyPredictor`를 명시적으로 로드하며 입력·모델 provenance가 맞지 않거나 Mock·잘못된 점수가 반환되면 결과 보고서를 저장하지 않습니다. 모델의 학습 정규화·실제 tokenizer separator·128토큰 처리는 기존 어댑터를 그대로 사용합니다. GPU로 바꾸거나 다른 revision을 쓸 때는 별도 실행으로 기록합니다.

기존 Test에 대한 이 명령은 재현 목적의 명시적 실행입니다. 이 출력으로 모델·라벨·임계값을 반복 최적화하지 않습니다. 실제 독립 평가에는 별도 데이터가 필요합니다.

## 새 독립 Test 후보의 입력과 승인 조건

CSV 필수 열: `id,hs01,hs02,label,profile_id,talk_id,official_split`; `hs03`은 선택입니다. 한 행은 같은 사용자의 2~3발화와 대표 정답 하나입니다. `label`은 아래 여섯 값과 정확히 같아야 합니다. 빈 정답·상처·중립을 임의로 다른 정답으로 바꾸지 않습니다.

`0 분노 / 1 기쁨 / 2 불안 / 3 당황 / 4 슬픔 / 5 무기력`

`examples/evaluation_candidate_provenance.template.json`을 private 위치에 복사해 데이터 담당자가 근거를 확인한 항목만 채웁니다. 기본 null은 미확인 상태이며 검사를 통과하지 않습니다.

- dataset ID·라벨 버전·source reference·로컬 사용 권한 근거
- 실제 후보 CSV 전체 원본 바이트의 소문자 SHA-256(`candidate_source_sha256`, 필수)
- 비교 학습 inventory의 파일 SHA-256과 모델 run fingerprint
- 학습·모델 선택·임계값 선택·이전 시험 사용 여부 및 확인 근거

```powershell
python examples/prepare_evaluation.py --train-json $trainJson --validation-json $validationJson --split-assignment $assignment --trainer-state $trainerState --model-config $modelConfig --candidate-csv evaluation-private/candidate.csv --candidate-dataset-id new-private-test-v1 --candidate-provenance evaluation-private/provenance.json --output evaluation_runs/candidate_audit.json
```

누수 비교는 확인한 학습·validation·기존 test inventory 전체와 수행합니다. 중복·미검사 항목·정답 클래스 누락·불명확한 사용 이력이 있으면 independent 모드가 차단됩니다. 개별 발화의 공통 문구도 검토 전에는 예외로 자동 허용하지 않는 보수적 검사입니다. 수동 문서의 미사용 주장만으로 과거 사용 이력을 기술적으로 증명할 수는 없습니다. 통과 결과는 `eligible_under_declared_history`이며 무조건적인 독립성 증명이 아닙니다.

예측 명령은 같은 옵션에 `--purpose independent_test`를 추가해 `examples/predict_evaluation.py`로 실행합니다. candidate 모드는 CSV·dataset ID·provenance 세 인자를 함께 요구하며 eligibility 실패 시 모델 로딩 전에 차단합니다.

### 후보 CSV와 gate의 결합 규칙

`candidate_source_sha256`은 CSV를 바이너리 모드로 읽은 **전체 바이트**의 SHA-256입니다. BOM·CRLF/LF·인코딩·행 순서·추가 열의 변경도 다른 파일로 취급합니다. provenance의 값이 누락/null/64자리 소문자 16진수 이외/실제 바이트와 불일치하면 차단합니다. 다음 명령으로 확인한 값을 private provenance에 기록합니다.

```powershell
(Get-FileHash -LiteralPath evaluation-private/candidate.csv -Algorithm SHA256).Hash.ToLowerInvariant()
```

`candidate_fingerprint`는 원본 바이트 해시에 **준비된 데이터의 의미와 순서**까지 결합합니다. 직렬화 버전은 `koemokit-candidate-v1`이며 다음 객체를 `json.dumps(ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)`로 직렬화한 UTF-8 바이트의 SHA-256입니다. 경로·시각·운영체제 값은 넣지 않습니다.

- 상위: `fingerprint_version`, `candidate_source_sha256`, `dataset_id`, `label_set_version`, `records`.
- `records`: 준비된 전체 행의 입력 순서 배열. 각 객체는 `prepared_row_number`(1부터), `official_split`, `profile_id`, `talk_id`, `partition`, `label`, `text_sha256`, `raw_turns_sha256`.
- `text_sha256`: 각 HS 발화를 NFC·공백 정규화한 뒤 ` [TURN] `으로 결합한 기존 Aigent 내용 해시. 저장된 내용 해시와 실제 대화가 다르면 거부합니다.
- `raw_turns_sha256`: `[hs01, hs02, hs03]` 배열을 같은 JSON 규칙으로 해시합니다. 정규화로 사라지는 메모리상 발화 변경도 구분합니다. 공통 입력 타입이 보존하는 원래 문자열을 사용하며 HS03의 null과 빈 문자열도 구분합니다.

레코드별 원문·ID·해시는 메모리 내 계산에만 쓰며 보고서에는 넣지 않습니다. 전체 원본 바이트 SHA와 전체 candidate fingerprint만 공개 가능한 집계 식별값으로 출력합니다. 파일 경로만 다른 동일 바이트·동일 dataset ID의 데이터는 같은 후보입니다.

gate는 승인·차단 모두 `candidate_dataset_id`, `candidate_source_sha256`, `candidate_fingerprint`, `label_set_version`, `fingerprint_version`과 차단 사유를 기록합니다. 유효한 후보 자체를 식별할 수 없는 경우 해당 식별값은 null이고 승인은 거부됩니다. 기준 모델 run fingerprint·split 파일 SHA·실제 기준 가중치 SHA도 `reference_binding`으로 묶습니다.

`validate_independent_test_gate()`는 승인 bool뿐 아니라 위 식별값을 현재 데이터에서 재계산한 값과 모두 비교합니다. CLI는 factory 호출 전에, `evaluation_predictions()`는 backend 접근·예측 전에 같은 검사를 수행합니다. 로드 시 보관한 CSV 경로를 내부에서만 사용하여 현재 파일 바이트도 다시 검사합니다. 완료 직전에도 검사해 추론 도중 파일이 바뀌면 성공 보고서를 반환하지 않습니다. 예측 CLI는 검증 실패 시 결과 파일을 만들지 않습니다. 준비 CLI는 차단 사유가 담긴 감사 보고서를 남기고 종료 코드 2를 반환할 수 있습니다.

**다른 후보로 gate를 재사용할 수 없습니다.** 동일 dataset ID라도 CSV·대화·정답·준비 순서·그룹 정보가 바뀌면 provenance의 파일 해시를 갱신하고 gate를 다시 생성해야 합니다. `{"eligible_under_declared_history": true}`만으로는 실행되지 않습니다.

gate는 서명된 승인 토큰이 아니며, 호출자가 Python 코드와 모든 메타데이터를 임의 조작하는 상황을 방어하지 않습니다. gate 통과는 인간이 제출한 사용 이력의 완전성을 증명하지 않으며 `independence_verified`는 계속 false입니다. 파일 검사는 원자적 잠금이 아니므로 실행 중 변경은 최종 재검사에서 보고서 생성을 거부하며 이미 수행된 예측을 되돌리지는 않습니다.

## 평가 담당자에게 공급하는 출력 계약

JSON 상위 필드: `schema_version`, `purpose`, `dataset_id`, `source_sha256`, `created_at`, `model`, `binding`, `label_order`, `rows`, `predictions`, `candidate_gate`, `independence_verified`, `metrics_computed`, `formal_performance_claim`, `scope_note`.

| predictions 필드 | 의미 |
| --- | --- |
| `prepared_row_number` | 준비된 전체 데이터의 1부터 시작하는 위치. historical 모드에서는 train/validation을 건너뛰므로 번호에 간격이 있음 |
| `label_true`, `label_true_id` | 정책 적용 후 정답과 고정 ID |
| `label_pred`, `label_pred_id` | 실제 모델 top-1 결과와 고정 ID |
| `confidence` | 유한한 0~1 top-1 softmax. 보정된 정확도가 아님 |
| `model_id`, `is_mock`, `label_set_version` | 실제 모델 식별자, 항상 False인 Mock 여부, 라벨 버전 |

`model`에는 실행한 Hub revision(로컬이면 null), run fingerprint, 로컬 가중치 SHA-256, 전처리 버전, max length, 장치, torch/transformers 버전을 기록합니다. 로컬 경로는 제거합니다. source 파일 해시와 준비 순서로 원본에 다시 연결하며, 원문·profile/talk ID·레코드별 내용 해시는 출력하지 않습니다. 이 결과 파일도 private 작업물로 보관합니다.

현재 지표 담당 함수는 main에 없습니다. 아래 배열 계약을 전달하며, 지표 함수 이름이나 결과 형식을 이 작업에서 구현·확정하지 않습니다.

```python
import json
with open("evaluation_runs/historical_predictions.json", encoding="utf-8") as stream:
    payload = json.load(stream)
y_true = [row["label_true"] for row in payload["predictions"]]
y_pred = [row["label_pred"] for row in payload["predictions"]]
labels = payload["label_order"]
# 평가 담당자의 지표 함수에 세 배열과 purpose/provenance를 전달합니다.
```

Accuracy/Macro-F1/Confusion Matrix·오류 유형·라벨 일치도는 평가 담당자가 구현합니다. 35개 공개 예제는 동작 확인·정성 분석용이며 정식 수치를 대표하지 않습니다.

## 데이터 권한과 미완료 항목

[AI Hub 데이터 페이지](https://aihub.or.kr/aihubdata/data/view.do?currMenu=115&topMenu=100&aihubDataSe=realm&dataSetSn=86), [이용정책](https://www.aihub.or.kr/intrcn/guid/usagepolicy.do?currMenu=151&topMenu=105), [FAQ](https://www.aihub.or.kr/aihubnews/faq/list.do)를 확인했습니다. 로컬 접근 가능 여부와 재배포 허용은 별개입니다. 이번에 원문·가공 데이터의 GitHub 재배포 권한을 확보하지 않았으며 커밋하지 않습니다. 사용자 계정의 승인·구체적 사용 조건까지 자동 검증하지 않습니다.

확보하지 못한 항목은 새 독립 Test와 그 미사용 이력, 실험 간 모델·정책 선택 이력 전체, 별도 평가 지표 함수입니다. 기존 원문의 명세 일치·중복 검증을 완료했다고 이 항목들까지 완료로 표시하지 않습니다.
