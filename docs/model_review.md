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

기존 문서의 internal-test Macro-F1은 0.689142입니다. 저장된 실험의 보고값이며 이번에 재현한 수치가 아닙니다. 모델 카드에 적힌 다른 데이터셋 성능과 직접 순위를 매기지 않습니다. 기존 24문장 runtime smoke report도 성능평가용 시험 결과와 구분합니다.

## 외부 비교 후보

아래는 각 작성자가 공개한 모델 카드 기준입니다. 현재 코드에 다운로드 또는 실행 기능을 추가하지 않았습니다.

| 후보와 출처 | 구조 / 라벨 | 카드의 라이선스 표시 | 검토 사항 |
| --- | --- | --- | --- |
| [Jinuuuu/KoELECTRA_fine_tunning_emotion](https://huggingface.co/Jinuuuu/KoELECTRA_fine_tunning_emotion) | KoELECTRA, angry/anxious/embarrassed/happy/heartache/sad | MIT | config의 영문 라벨과 인덱스 확인. 학습 데이터의 provenance 추가 확인 필요 |
| [GGARA02/kcelectra-korean-emotion](https://huggingface.co/GGARA02/kcelectra-korean-emotion) | KcELECTRA, 분노/기쁨/불안/당황/슬픔/상처 | aihub-terms-of-use | AI Hub 감성대화 기반. config 파일의 실제 매핑은 이번 조회에서 확인하지 못함 |
| [YMmim/klue-bert-emotion-6](https://huggingface.co/YMmim/klue-bert-emotion-6) | KLUE-BERT, 기쁨/슬픔/분노/불안/당황/상처 | CC-BY-NC-4.0 | 공감형 대화 기반. 비상업 조건 및 config 실제 매핑 추가 확인 필요 |

외부 후보는 모두 상처 계열을 포함하며 무기력이 없습니다. 따라서 지금의 6분류와 그대로 같은 조건의 벤치마크를 만들 수 없습니다. 팀이 (1) 원본 6감정으로 통일하거나 (2) 무기력 정의를 확정하고 여러 base model을 같은 데이터·라벨로 재학습하는 방법 중 하나를 선택해야 합니다.

## 다음 연결 작업

1. 팀에서 라벨과 단일 문장/대화 입력 범위를 확정합니다.
2. 기존 코드 저장소에는 LICENSE 파일을 확인하지 못했습니다. 코드를 가져오기 전 권리·라이선스를 정리합니다. 이번 KoEmoKit API/mock은 새로 작성했습니다.
3. 로컬 adapter를 구현할 때 가중치 경로, config 매핑, 모델 버전과 입력 모드를 명시합니다.
4. 합성 문장으로 실제 로드·추론을 확인한 뒤, 확정된 새 평가 계획에 따라 비교합니다.

이번에는 기존 원본 데이터·예측 레코드·가중치를 KoEmoKit에 복사하지 않았습니다.
