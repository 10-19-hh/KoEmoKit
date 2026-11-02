# taxonomy-v2 실제 추론 어댑터

`koemokit.taxonomy.TaxonomyPredictor`는 같은 사용자의 `hs01`, `hs02`, 선택 `hs03`을 받아 기존 `Prediction`을 반환합니다. 모델 담당의 모듈이며 기존 공통 API, CSV/CLI, 웹 화면은 변경하지 않습니다.

## 설치와 인증

저장소 루트에서 가상환경을 만들고 설치합니다. 모델 의존성은 선택 설치이며, 기본 Mock 사용에는 torch/transformers가 필요하지 않습니다.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev,model]"
.\.venv\Scripts\hf.exe auth login
```

Hugging Face의 비공개 모델을 읽을 권한이 있는 계정으로 로그인합니다. [공식 인증 안내](https://huggingface.co/docs/huggingface_hub/package_reference/authentication)의 저장된 로그인 또는 프로세스의 `HF_TOKEN`을 라이브러리가 사용합니다. 토큰을 함수 인자·CLI 인자·소스·보고서에 넣지 않습니다. 로컬 모델은 Hub 인증 없이 사용 가능합니다.

선택 의존성은 `torch>=2.6,<3`, `transformers>=4.57.6,<5`입니다. 학습 artifact에 기록된 Transformers 4.57.6으로 검증했습니다. GPU용 PyTorch 설치는 [공식 설치 안내](https://pytorch.org/get-started/locally/)를 따릅니다.

## Python 호출과 명시적 로딩

```python
from koemokit import ConversationInput, predict_conversation, predict_conversations
from koemokit.taxonomy import TaxonomyPredictor

predictor = TaxonomyPredictor()  # 이 단계에서는 ML 라이브러리 import나 다운로드 없음
predictor.load()                # config·토크나이저·가중치를 명시적으로 로드
conversation = ConversationInput("내일 발표가 있어.", "실수할까 봐 걱정돼.")
result = predict_conversation(conversation, predictor=predictor)
many = predict_conversations([conversation, conversation], predictor=predictor)
assert result.is_mock is False and result.text == conversation.text
print(predictor.metadata)
```

기본 Hub ID는 `edgar1019/aigent-emotion-taxonomy-v2`이며 기본 revision은 `3b54fc9fd521f7fc92f58e814368b35477847554`로 고정합니다. 다른 revision은 생성자의 `revision=`으로 명시합니다. Hub에서는 config가 해석한 commit에 토크나이저와 가중치도 고정합니다. 실제 사용한 revision은 `metadata`에서 확인합니다.

로컬 배포본도 지원합니다.

```python
from pathlib import Path
predictor = TaxonomyPredictor(Path(r"C:\models\taxonomy-v2"), device="cpu").load()
```

슬래시가 있는 문자열 상대 경로는 Hugging Face의 `owner/repo` ID와 모양이 같으므로 로컬임을 명시할 수 있습니다.

```python
predictor = TaxonomyPredictor("models/taxonomy-v2", source_kind="local").load()
```

| 배치 | 필요한 구조 |
| --- | --- |
| HF 형식 단일 폴더 | `config.json`, `model.safetensors`, 저장된 토크나이저 파일 |
| Aigent artifact 루트 | `model/config.json`, `model/model.safetensors`, `tokenizer/` |

artifact 루트의 `run_config.json`, `label_classes.json`이 있으면 함께 검증합니다. 로컬 경로에는 Hub revision을 지정하지 않습니다. 로컬은 항상 `local_files_only=True`이며, 잘못된 절대 경로나 `Path`를 Hub ID로 재시도하지 않습니다. `models/taxonomy-v2`처럼 슬래시가 포함된 문자열은 Hub의 `owner/repo` 형식과 구분하기 어려우므로 상대 경로는 `source_kind="local"` 또는 서버 변수 `KOEMOKIT_MODEL_SOURCE=local`을 권장합니다. 해당 경로가 없으면 원격 Hub로 재시도하지 않고 오류를 반환합니다. `source_kind="hub"`는 Hub ID를 명시적으로 선택하고, 기본값 `auto`는 기존 동작을 유지합니다. `pytorch_model.bin`만 있는 배포본은 이 어댑터에서 지원하지 않습니다.

기본 장치는 CPU입니다. `device="cuda"` 또는 `"mps"`를 명시했는데 사용할 수 없으면 오류로 종료합니다. 모델은 `eval()`과 `torch.inference_mode()`로 실행하고, 같은 인스턴스의 로드·추론은 잠금으로 직렬화합니다. 공통 배치 API는 기존 계약대로 단건 메서드를 반복 호출합니다.

## Factory: CSV/CLI 및 Streamlit

무인자 Factory는 **`koemokit.taxonomy:create_taxonomy_predictor`**입니다. 함수 호출 시 명시적으로 모델을 로드하고 준비된 예측기를 반환합니다. 업로드 파일이나 브라우저 입력으로 설정을 받지 않습니다.

| 서버 환경 변수 | 기본값 / 의미 |
| --- | --- |
| `KOEMOKIT_MODEL_PATH` | 기본 Hub ID; 또는 로컬 artifact 디렉터리 |
| `KOEMOKIT_MODEL_SOURCE` | `auto` (기본), `local`, `hub` 중 선택; 상대 로컬 경로는 `local` 권장 |
| `KOEMOKIT_MODEL_REVISION` | 기본 모델은 위 고정 commit; 다른 Hub ID는 해당 저장소 기본 revision. 로컬에서는 설정 해제 |
| `KOEMOKIT_MODEL_DEVICE` | `cpu`; `cuda`, `mps` 선택 가능 |
| `KOEMOKIT_LOCAL_FILES_ONLY` | `false`; `true`이면 Hub도 캐시만 사용. 빈 값·다른 값은 오류 |

로컬 모델을 쓰는 예시입니다. HF 기본 모델은 `KOEMOKIT_MODEL_PATH`를 설정하지 않아도 됩니다. `KOEMOKIT_MODEL_SOURCE`는 로컬/Hub **출처 구분**, `KOEMOKIT_LOCAL_FILES_ONLY`는 Hub를 사용할 때도 **네트워크 접속을 막는 옵션**으로 서로 다릅니다.

```powershell
$env:KOEMOKIT_MODEL_PATH = "C:\models\taxonomy-v2"
$env:KOEMOKIT_MODEL_SOURCE = "local"
$env:KOEMOKIT_LOCAL_FILES_ONLY = "true"
Remove-Item Env:KOEMOKIT_MODEL_REVISION -ErrorAction SilentlyContinue
.\.venv\Scripts\python.exe -m koemokit.csv_cli analyze data/examples/sample_dialogues.csv --input-format dialogue --factory koemokit.taxonomy:create_taxonomy_predictor --batch --output taxonomy_results.csv
```

JSON은 새 출력 경로 `taxonomy_results.json`을 사용합니다. 기존 출력 파일은 기본적으로 덮어쓰지 않습니다. 문자열 `id,text` 모드용 factory가 아니므로 반드시 `--input-format dialogue`를 지정합니다.

Streamlit은 이미 있는 서버 factory 설정을 사용합니다.

```powershell
$env:KOEMOKIT_PREDICTOR_FACTORY = "koemokit.taxonomy:create_taxonomy_predictor"
.\.venv\Scripts\python.exe -m streamlit run app/csv_app.py --server.address 127.0.0.1 --server.maxUploadSize 20
```

권한·파일·의존성·설정·추론 오류는 오류로 전파하며 Mock으로 대체하지 않습니다. 같은 브라우저 세션의 예측기 재사용은 기존 웹 레이어가 관리합니다.

## Aigent와 일치시키는 전처리·결과

기준은 [Aigent commit 5b67b78의 normalize_text](https://github.com/musicmalgon/Aigent/blob/5b67b78197f68e38c403cb2fad48ea87d537f537/services/ai/src/remind_ai/data/emotion_dataset.py), [transformer_inference_text](https://github.com/musicmalgon/Aigent/blob/5b67b78197f68e38c403cb2fad48ea87d537f537/services/ai/src/remind_ai/data/transformer_dataset.py), [기존 실제 추론 경로](https://github.com/musicmalgon/Aigent/blob/5b67b78197f68e38c403cb2fad48ea87d537f537/services/ai/src/emotion/coarse_transformer.py)입니다. 기존 서비스 전체를 복사하거나 의존하지 않고 필요한 변환을 구현했습니다.

1. 같은 사용자 발화의 경계를 유지한 채 발화별 Unicode NFC → 양끝 공백 제거 → 연속 Unicode 공백을 한 칸으로 정규화합니다.
2. None·빈 문자열·공백뿐인 `hs03`은 제외합니다. AI·상담사 발화를 추가하거나 누락된 발화를 복제하지 않습니다.
3. **저장된 토크나이저의 `sep_token` 양쪽에 한 칸씩** 두고 발화를 연결합니다. 이 배포본은 RoBERTa이지만 `BertTokenizer` 기반이며 실제 구분자는 `[SEP]`입니다. `</s>`나 표시용 줄바꿈을 하드코딩하지 않습니다.
4. 기존 추론과 같이 `truncation=True, max_length=128, padding=True, return_tensors="pt"`로 토큰화합니다. 오른쪽 truncation/padding 설정을 검증합니다. 한 발화의 내부 줄바꿈을 발화 경계로 재해석하지 않습니다.
5. 여섯 logits에 softmax를 적용하고 top-1을 반환합니다. 동점은 ID가 작은 라벨을 선택합니다.

ID 순서는 `0 분노 / 1 기쁨 / 2 불안 / 3 당황 / 4 슬픔 / 5 무기력`, 라벨 버전은 `remind-coarse-v2`입니다. config의 양방향 라벨 매핑·모델 유형·분류 방식·라벨 버전을 검사합니다. classifier 가중치가 누락되어 임의 초기화되거나 저장 구조가 맞지 않는 로드는 거부합니다. `trust_remote_code=False`, `use_safetensors=True`를 사용합니다. [공식 모델 로딩 문서](https://huggingface.co/docs/transformers/main_classes/model)

`Prediction.text`는 **정규화 전 `conversation.text`**입니다. `is_mock=False`, `confidence`는 top-1 softmax 점수이며 보정된 정확도를 뜻하지 않습니다. `model_id`에는 모델 버전과 Hub commit 또는 로컬 run fingerprint를 기록합니다. 정상적인 로컬 taxonomy 체크포인트에 run fingerprint가 없다면 safetensors 파일을 읽어 결정적인 SHA-256 식별값을 생성합니다. 이 경우 파일 읽기 비용이 한 번 추가되며, 가중치 파일 자체가 없다면 로딩에 실패합니다. 사용한 source 종류와 필요한 해시 정보는 `metadata`로 제공합니다.

기존 Aigent의 0.65 confidence·0.15 margin 기권 정책과 6개 확률은 현재 `Prediction` 계약에 들어 있지 않습니다. 이번에는 raw top-1을 유지하며 정책을 임의 적용하지 않습니다. 따라서 별도 검토 정책을 지정하지 않으면 CSV의 `needs_review=None`입니다. CLI의 `--review-threshold`는 점수만 보는 기존 기능이며 Aigent의 margin 정책 전체를 재현하는 기능은 아닙니다. 원본 API/팀원 출력 규격은 확장하지 않았습니다.

## 재현과 테스트

```powershell
.\.venv\Scripts\python.exe -m pytest -q
# 접근 가능한 학습 모델이 있을 때만 opt-in 실제 통합 테스트 실행
$env:KOEMOKIT_TEST_MODEL_PATH = "C:\models\taxonomy-v2"
.\.venv\Scripts\python.exe -m pytest tests/test_taxonomy_integration.py -q
# Factory 설정을 사용해 직접 작성한 예제·가중치 해시·메타데이터 기록
.\.venv\Scripts\python.exe examples/taxonomy_smoke.py --output taxonomy_smoke.json
```

`test_taxonomy.py`는 네트워크·학습 가중치 없이 계약과 실패 동작을 검사합니다. `test_taxonomy_integration.py`의 작은 무작위 체크포인트는 실제 라이브러리·저장/로드·CLI 경로 검사 전용입니다. 학습 모델 검증은 `KOEMOKIT_TEST_MODEL_PATH`를 지정한 테스트 및 smoke 보고서로 구분합니다. 지정하지 않으면 학습 모델 테스트는 명시적으로 skip합니다. 모델 선택이 되어 있는데 접근이나 로드가 실패하면 테스트 실패로 기록합니다.

실제 실행 결과와 검증 환경은 [2026-10-28 검증 기록](taxonomy_verification.md)에 기록합니다. 합성 예제의 연결 확인은 독립 시험 데이터의 Accuracy/Macro-F1 평가가 아닙니다. 모델 가중치·토큰·AI Hub 원문은 커밋하지 않습니다. KoEmoKit 코드의 [MIT 라이선스](../LICENSE)와 외부 모델·데이터의 이용 및 배포 조건은 별개입니다. 자세한 적용 범위는 [라이선스 안내](licensing.md)를 참고하세요.
