# 기존 모델과 비교 후보 검토

확인일: 2026-10-27. 코드·모델 카드·로컬 메타데이터를 확인한 결과이며, 이번 작업에서 가중치를 로드하거나 정식 시험 데이터를 재평가하지 않았습니다.

## 기존 Aigent 모델

검토 기준: [musicmalgon/Aigent, commit 5b67b78197f68e38c403cb2fad48ea87d537f537](https://github.com/musicmalgon/Aigent/tree/5b67b78197f68e38c403cb2fad48ea87d537f537).

- 기반 모델: `klue/roberta-base`. 로컬 artifact 이름은 `klue-roberta-remind-coarse-v2-e25e28`입니다.
- 로컬에서 `model/config.json`, 약 443MB의 `model.safetensors`, `tokenizer/`, `label_classes.json`, `run_config.json` 존재를 확인했습니다.
- config의 모델 버전은 `klue-roberta-remind-coarse-v2`, 라벨 정의는 `remind-coarse-v2`입니다. 폴더명과 config 버전이 다르므로 재현 시 run fingerprint와 함께 기록해야 합니다.
- ID 순서는 `0 분노 / 1 기쁨 / 2 불안 / 3 당황 / 4 슬픔 / 5 무기력`입니다. 현재 KoEmoKit 기획과 이름·순서가 일치합니다.
- [v2 라벨 정책](https://github.com/musicmalgon/Aigent/blob/5b67b78197f68e38c403cb2fad48ea87d537f537/services/ai/config/emotion_label_policy_v2.json)은 원본 `상처`를 제외하고 E25/E28을 `무기력`으로 처리합니다. 일반 모델의 `상처`를 그대로 `무기력`으로 바꾼 구조가 아닙니다.
- [학습 코드](https://github.com/musicmalgon/Aigent/blob/5b67b78197f68e38c403cb2fad48ea87d537f537/services/ai/src/remind_ai/models/transformer_classifier.py)의 기본값과 로컬 run config 모두 KLUE-RoBERTa와 max_length=128을 가리킵니다.
- 저장소에는 TF-IDF baseline, neutral gate도 존재합니다. 이번에는 감정 분류 본체의 인터페이스를 중심으로 검토했습니다.

### 입력과 결과

[기존 서비스 문서](https://github.com/musicmalgon/Aigent/blob/5b67b78197f68e38c403cb2fad48ea87d537f537/services/ai/docs/coarse_emotion_inference.md)와 [추론 코드](https://github.com/musicmalgon/Aigent/blob/5b67b78197f68e38c403cb2fad48ea87d537f537/services/ai/src/emotion/coarse_transformer.py)를 확인했습니다.

- 기존 HTTP 경로는 `POST /v2/emotions/classify`입니다.
- 필수 HS01·HS02와 선택 HS03을 학습 정규화 함수 및 토크나이저 구분자로 결합합니다.
- 6개 확률과 top-1/top-2 차이(margin)를 반환합니다.
- 임시 기본 정책은 confidence 0.65 이상, margin 0.15 이상입니다. 미달하면 raw prediction은 유지하고 최종 emotion은 null로 둡니다.
- import 시 모델을 받지 않고 명시적 load로 로컬 가중치를 로드합니다.

단일 문장을 HS01·HS02에 복제해 넣는 방식은 학습 입력과 달라질 수 있어 채택하지 않았습니다. KoEmoKit에서 단일 문장을 지원하려면 별도 입력 모드 또는 단일 문장 기준 재학습/검증이 필요합니다.

### 성능 정보의 의미

기존 coarse baseline 문서의 internal-test Macro-F1 0.689142는 상처를 포함하는 이전 6분류 실험의 보고값입니다. 현재 taxonomy-v2의 성능으로 옮기지 않습니다. 후속 조사에서 현재 로컬 taxonomy-v2 artifact에 기록된 값과 데이터 분할을 별도로 확인했으며, [평가 데이터 조사 기록](evaluation_data_audit.md)에 근거와 한계를 정리했습니다. 과거 수치는 이번에 지표를 재현한 결과가 아닙니다. 모델 카드에 적힌 다른 데이터셋 성능과 직접 순위를 매기지 않습니다. 기존 24문장 runtime smoke report도 성능평가용 시험 결과와 구분합니다.

## 추가로 확인한 사용자 Hugging Face 모델

### 감정 분류: edgar1019/aigent-emotion-taxonomy-v2

[모델 저장소](https://huggingface.co/edgar1019/aigent-emotion-taxonomy-v2)는 비공개이며, 로그인된 브라우저에서 설명과 설정 파일을 확인했습니다. 확인한 저장소 revision은 `3b54fc9fd521f7fc92f58e814368b35477847554`입니다.

- [config.json](https://huggingface.co/edgar1019/aigent-emotion-taxonomy-v2/blob/3b54fc9fd521f7fc92f58e814368b35477847554/config.json)의 구조는 `RobertaForSequenceClassification`, 태스크는 `single_label_classification`입니다.
- 출력은 앞서 확인한 분노·기쁨·불안·당황·슬픔·무기력의 동일한 ID 순서입니다.
- 모델 버전 `klue-roberta-remind-coarse-v2`, 라벨 버전 `remind-coarse-v2`, run fingerprint `7f383c6802063777140abfa732eee57d8cec8b01eb526f72c152feb20ceb6f3c`가 로컬 artifact와 일치합니다. 동일 학습 실행의 배포본이라는 근거가 되지만, 가중치 파일 자체의 해시 대조는 하지 않았습니다.
- [run_config.json](https://huggingface.co/edgar1019/aigent-emotion-taxonomy-v2/blob/3b54fc9fd521f7fc92f58e814368b35477847554/run_config.json)도 기반 모델 `klue/roberta-base`, HS01/HS02/HS03 입력, max_length=128을 명시합니다.
- 모델·토크나이저 파일이 저장소 루트에 함께 있습니다. 비공개 저장소이므로 팀원별 접근 권한 또는 별도 로컬 배치가 필요합니다.

KoEmoKit의 첫 실제 감정 모델 어댑터는 이 모델을 우선 대상으로 삼습니다. 현재 mock과 라벨 이름이 같아도 입력 처리·라벨 버전·신뢰도 정책은 실제 어댑터에서 별도로 명시해야 합니다. 단일 문장 입력 검증 과제는 그대로 남아 있습니다.

### 번아웃 신호: edgar1019/aigent-stage2-burnout-multilabel-v1

[모델 카드](https://huggingface.co/edgar1019/aigent-stage2-burnout-multilabel-v1)와 revision `d9e4138441300f79e3cdd7cdbea922d71360f52c`의 [model/config.json](https://huggingface.co/edgar1019/aigent-stage2-burnout-multilabel-v1/blob/d9e4138441300f79e3cdd7cdbea922d71360f52c/model/config.json), [label_mapping.json](https://huggingface.co/edgar1019/aigent-stage2-burnout-multilabel-v1/blob/d9e4138441300f79e3cdd7cdbea922d71360f52c/label_mapping.json), [thresholds.json](https://huggingface.co/edgar1019/aigent-stage2-burnout-multilabel-v1/blob/d9e4138441300f79e3cdd7cdbea922d71360f52c/thresholds.json), [run_config.json](https://huggingface.co/edgar1019/aigent-stage2-burnout-multilabel-v1/blob/d9e4138441300f79e3cdd7cdbea922d71360f52c/run_config.json)을 확인했습니다.

| ID | 출력 키 | 설명용 번역 |
| --- | --- | --- |
| 0 | exhaustion | 탈진 |
| 1 | overload | 과부하 |
| 2 | helplessness | 무기력감 |
| 3 | low_efficacy | 낮은 효능감 |
| 4 | anxiety | 불안 |
| 5 | irritability | 과민·짜증 |

- 구조는 RoBERTa이지만 `multi_label_classification`입니다. sigmoid를 각 출력에 독립적으로 적용하므로 여러 신호가 동시에 나타날 수 있고 확률 합은 1이 아닙니다.
- 모델 버전은 `klue-roberta-stage2-burnout-signals-v1`, max_length=256입니다. masked BCE 학습과 새 Stage 2 분류 헤드를 사용합니다.
- model config, threshold metadata, 모델 카드 모두 배포 상태를 `shadow_only`로 표시합니다.
- calibration 파일의 `anxiety`만 status=`validated`, threshold=0.65입니다. 나머지 5개는 status=`blocked`, threshold=1.0으로 명시되어 있습니다. 임계값 숫자만 검사하지 말고 status도 확인해야 합니다.
- anxiety 지표는 validation 100건에서 TP=4, FP=1, FN=31이며 precision=0.8, recall≈0.1143입니다. 파일의 validated는 그 실험의 게이트 상태이며 전반적인 성능 보장을 의미하지 않습니다.
- 모델 카드는 `informational_only=true`, `risk_score_eligible=false`를 유지하도록 요구합니다.
- 저장소는 `model/`과 `tokenizer/`가 분리된 구조입니다. 페이지의 자동 생성 pipeline 예시를 그대로 쓰기보다 artifact 배치 구조를 명시해야 합니다.

이 모델은 이번 MVP에서 제외합니다. 후속 확장 시에는 라벨별 확률·임계값·검증 상태를 보존하는 별도의 `BurnoutSignals` 결과 형식과 mock이 필요합니다. 현재 `Prediction.label`에 넣거나 6감정 모델과 동일한 confusion matrix로 비교하지 않습니다.

두 Hugging Face 저장소의 모델 카드에서 명시적 라이선스 선언을 확인하지 못했습니다. 코드·가중치·학습 데이터의 배포 조건은 각각 확인해야 합니다.

## 외부 비교 후보

아래는 각 작성자가 공개한 모델 카드 기준입니다. 현재 코드에 다운로드 또는 실행 기능을 추가하지 않았습니다.

| 후보와 출처 | 구조 / 라벨 | 카드의 라이선스 표시 | 검토 사항 |
| --- | --- | --- | --- |
| [Jinuuuu/KoELECTRA_fine_tunning_emotion](https://huggingface.co/Jinuuuu/KoELECTRA_fine_tunning_emotion) | KoELECTRA, angry/anxious/embarrassed/happy/heartache/sad | MIT | config의 영문 라벨과 인덱스 확인. 학습 데이터의 provenance 추가 확인 필요 |
| [GGARA02/kcelectra-korean-emotion](https://huggingface.co/GGARA02/kcelectra-korean-emotion) | KcELECTRA, 분노/기쁨/불안/당황/슬픔/상처 | aihub-terms-of-use | AI Hub 감성대화 기반. config 파일의 실제 매핑은 이번 조회에서 확인하지 못함 |
| [YMmim/klue-bert-emotion-6](https://huggingface.co/YMmim/klue-bert-emotion-6) | KLUE-BERT, 기쁨/슬픔/분노/불안/당황/상처 | CC-BY-NC-4.0 | 공감형 대화 기반. 비상업 조건 및 config 실제 매핑 추가 확인 필요 |

외부 후보는 모두 상처 계열을 포함하며 무기력이 없습니다. taxonomy-v2의 무기력을 포함한 6라벨을 유지하기로 결정했으므로, 이 외부 후보들을 그대로 같은 조건의 벤치마크에 넣지 않습니다. 우선 기존 taxonomy 모델을 연결·평가하고, 이후 같은 라벨·입력·독립 시험 데이터로 비교할 수 있는 후보만 추가합니다. 추가 학습 여부도 기본 모델의 평가 후 판단합니다.

## 다음 연결 작업

1. taxonomy-v2의 6라벨을 유지하고 HS01·HS02·선택 HS03 대화 입력을 기본으로 구현합니다. 단일 문장 지원은 별도 검증합니다.
2. 기존 코드 저장소에는 LICENSE 파일을 확인하지 못했습니다. 코드를 가져오기 전 권리·라이선스를 정리합니다. 이번 KoEmoKit API/mock은 새로 작성했습니다.
3. 로컬 adapter를 구현할 때 가중치 경로, config 매핑, 모델 버전과 입력 모드를 명시합니다.
4. 합성 대화로 실제 로드·추론 및 전처리 일치를 확인하고 통합 테스트를 추가합니다. 이후 독립 시험 데이터로 기본 모델을 평가합니다.

결정된 MVP 범위와 팀별 작업은 [진행 계획](development_plan.md)을 기준으로 관리합니다.

이번에는 기존 원본 데이터·예측 레코드·가중치를 KoEmoKit에 복사하지 않았습니다.

## 후속 어댑터 구현

위 내용은 2026-10-27 조사 당시 기록입니다. 이후 구현한 실제 예측기·설치·인증·CLI/웹 Factory는 [taxonomy 어댑터 안내](taxonomy_adapter.md), 실제 실행 여부와 환경·가중치 해시는 [2026-10-28 검증 기록](taxonomy_verification.md)에서 관리합니다. 조사 당시 미실행 기록을 성능 검증 결과로 바꾸지 않습니다.
