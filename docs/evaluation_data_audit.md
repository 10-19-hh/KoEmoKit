# Aigent 평가 데이터 조사 — 2026-10-28

기준 main은 PR #7·#9가 병합된 `0454e2f`입니다. PR #8과 평가 담당자의 파일은 변경하지 않았습니다. 이 기록은 실제 데이터의 집계·명세 대조와 실행 범위를 설명하며 모델 성능 수치를 새로 산출하지 않습니다.

## 확인된 데이터 계보

- 출처: AI Hub 감성 대화 말뭉치. 로컬 공식 Training.json **51,628건**, Validation.json **6,640건**, 합계 **58,268건**을 읽었습니다.
- 제공된 폴더의 `Training_221115_add`·`Validation_221115_add` 내 동일 말뭉치 사본도 파일 SHA-256으로 대조했습니다. 두 파일은 위 입력과 각각 바이트 단위로 같아 새 독립 시험 데이터가 아니었습니다.
- 적용 정책: 고정 Aigent commit `5b67b78197f68e38c403cb2fad48ea87d537f537`의 매핑 및 taxonomy-v2. 상처 계열 **10,149건** 제외 후 **48,119건**입니다. E25·E28을 무기력으로 적용했습니다. 원문이나 라벨을 임의 변경하지 않았습니다.
- `annotation_revision=None`, approved decision 0인 로컬 실험 기록과 맞는 결정적 매핑입니다. 이번 loader는 다른 annotation overlay를 지원한다고 주장하지 않습니다.
- TF-IDF v2의 비공개 `private/split_assignment.json`을 발견했고, 원문 내용 해시·ID·정답·official source·정확한 membership이 준비된 모든 레코드와 일대일로 일치했습니다.
- checkpoint trainer_state의 exact split fingerprint와 명세를 대조했고, provenance SHA-256은 배포 모델 config의 run fingerprint `7f383c6802063777140abfa732eee57d8cec8b01eb526f72c152feb20ceb6f3c`와 일치했습니다.

이는 발견한 로컬 파일들이 서로 같은 학습 실행을 가리킨다는 근거입니다. 외부에 서명된 전체 학습 로그나 모든 모델 선택 이력을 확보했다는 뜻은 아닙니다.

## 공식 구분과 실제 내부 분할

Aigent 학습 코드는 공식 두 파일을 합쳐 v2 정책을 적용하고, TF-IDF에서 만든 정확한 분할 명세를 재사용합니다. 공식 Validation을 그대로 holdout으로 남기지 않습니다.

| 내부 분할 | 레코드 | profile 그룹 | 공식 Training 출처 | 공식 Validation 출처 |
| --- | ---: | ---: | ---: | ---: |
| Train | 38,553 | 1,280 | 34,084 | 4,469 |
| Validation | 4,573 | 160 | 3,987 | 586 |
| Test | 4,993 | 160 | 4,415 | 578 |
| 합계 | 48,119 | 1,600 | 42,486 | 5,633 |

따라서 공식 Validation 전체를 현재 모델의 독립 Test로 평가하면 학습에 사용된 레코드가 섞입니다. 6,640건 중 v2 유지 대상은 5,633건이며 그중 4,469건이 내부 Train에 속합니다.

그룹 분할은 source의 profile ID를 사용합니다. 이 값이 실제 개인 단위 ID인지 입증하지 못했으므로 **profile 그룹 분리**로 표현합니다. label 분포와 크기를 보는 200개 후보에서 seed 108이 선택되었고 기준 random_state는 42입니다. 내부 validation으로 best epoch를 선택한 뒤 Test를 평가하는 코드·기록이 있으며, 원문을 읽어 같은 분할을 새로 추정한 것이 아니라 저장 명세를 그대로 대조했습니다.

## 직접 다시 계산한 중복 검사

아래 값은 각 쌍에서 공통인 **고유 키/문자열 수**입니다. 공통 발화가 포함된 레코드의 수나 중복률과 다릅니다.

| 분할 쌍 | profile ID | profile+talk 키 | 내용 SHA-256 | 정규화 대화 전체 | 정규화 개별 발화 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train–Validation | 0 | 0 | 0 | 0 | 56 |
| Train–Test | 0 | 0 | 0 | 0 | 65 |
| Validation–Test | 0 | 0 | 0 | 0 | 6 |

개별 발화에는 일반적인 공통 표현이 포함될 수 있으므로 이 수치만으로 모델 선택 누수를 확정하지 않습니다. 동시에 기존 대화 전체 검사만으로 **문장 중복까지 없다**고 말할 수도 없습니다. 유사 문장·의역·실제 사람 중복은 검사 범위 밖입니다. 정규화는 NFC·공백 및 Aigent의 ASCII 대소문자 접기와 같습니다.

분할 내부에서 `(profile_id,talk_id)`가 반복되는 초과 레코드는 Train 4,278, Validation 570, Test 553입니다. 내용이 다른 레코드가 포함되므로 이 키만으로 결합하거나 행을 삭제하지 않습니다. official source와 내용 해시까지 포함한 정확한 키는 48,119개 모두 유일했습니다. Test 안에는 같은 전체 내용 해시를 가진 초과 레코드가 1건 있습니다. 과거 재현에서는 이를 유지하며, 새 독립 Test 후보의 중복은 차단합니다.

## 과거 수치·선택 이력의 해석

- 과거 문서의 `0.689142`는 [이전 coarse baseline 안내](https://github.com/musicmalgon/Aigent/blob/5b67b78197f68e38c403cb2fad48ea87d537f537/services/ai/docs/transformer_coarse_baseline_guide.md)에 있는 **상처 포함 6분류** 보고값입니다. 라벨과 모집단이 현재 taxonomy-v2와 다릅니다.
- 현재 로컬 taxonomy-v2 artifact의 evaluation_summary에는 internal Test Macro-F1 `0.680531`, validation `0.678044`, best epoch 2가 보고돼 있습니다. **파일의 과거 보고값을 읽은 것이며 이번에 지표를 계산·재현한 값이 아닙니다.** 이 파일들은 발견한 로컬 artifact의 기록으로 취급하고 현재 KoEmoKit의 새 성능으로 인용하지 않습니다.
- 학습 코드·metadata는 한 실행에서 validation 선택 후 internal Test 평가 및 재평가 guard를 보여 줍니다. Test 예측·모델 비교 산출물도 이미 존재합니다. 여러 실험·라벨 정책·임계값 선택에 Test가 이후 사용되었는지 전체 이력은 확인하지 못했습니다.
- 원문/명세 일치와 분할 간 전체 대화 중복 0은 확인했지만, **현재 확보한 internal Test를 새 독립 시험 데이터로 확정하지 않습니다.** 별도 후보 데이터와 사용 이력 근거가 필요합니다.

## 입력·학습 명세의 파일 식별

개별 레코드 해시·원문·식별자는 기록하지 않습니다. 다음은 재현에 사용하는 파일 전체의 SHA-256입니다.

| 파일 역할 | SHA-256 |
| --- | --- |
| 공식 Training JSON | `2058597b779057fa4c9216539ca50f05bb9343ec1816d133839f1b85fd86dd99` |
| 공식 Validation JSON | `217886133fcb2205e1e4714c34473bc6fee05afbbfafcb80b69ea759cb5db90b` |
| 비공개 split assignment | `dd077b7a3505a0283b19710a9e29e3f441f19cca5211b47ad4a58e06cc3807ae` |
| checkpoint trainer_state | `c0f5a52a3dd7d5c6437d0593b74d6cfa2166c21d75e016837b722cdd7425f844` |
| 배포 model config | `b3e25a59c1155ed9fd46d736cd13b2a8ed725be81d1a06cf4b3ca17936e0e896` |

모델 가중치·토크나이저 해시는 기존 [실제 모델 검증 기록](taxonomy_verification.md)을 참고합니다. 데이터와 명세를 GitHub에 복사하지 않았습니다.

## 실행 범위와 미완료 항목

원문 준비·정확한 membership·배포 모델 provenance 연결과 집계 검사를 실행했습니다. 실행한 예측 공급과 회귀 테스트 결과는 아래 후속 검증 기록에 추가합니다. 새 독립 시험셋과 전체 test 미사용 이력, 평가 담당자의 지표 함수는 확보/구현되지 않았습니다. 불명확한 부분을 합성 fixture나 공개 예제의 성공으로 대신하지 않습니다.

재현 명령과 평가 담당자에게 전달할 출력 계약은 [evaluation_protocol.md](evaluation_protocol.md)에 있습니다.

## 실제 실행·최종 검증 기록

| 구분 | 이번 작업의 결과 |
| --- | --- |
| 원문 대조 | 58,268건에서 v2 48,119건을 준비해 내용·정답·정확한 membership 일치 확인 |
| 실제 모델 예측 | 기존 internal Test **4,993건**에 실제 TaxonomyPredictor를 한 번 실행해 정답·예측 쌍 생성 |
| 결과 용도 | `purpose=historical_replay`, `metrics_computed=false`, `formal_performance_claim=false`, `independence_verified=false` |
| 후속 대조 | 생성한 4,993개 정답·prepared row 위치·가중치 SHA가 기준 원문/명세/모델과 일치함을 다시 확인 |
| 최종 전체 pytest | **508 passed in 104.40s**, skip 없음. 기존 439개 + 새 합성 fixture 검사 69개 |
| 패키징 | wheel 빌드 및 ML 의존성을 import하지 않는 새 모듈 import 검사 |

환경은 Windows / Python 3.14.3 / torch 2.12.0+cpu / transformers 4.57.6 / CPU입니다. 단건 대화 메서드를 순서대로 호출했으며 임계값이나 모델을 최적화하지 않았습니다. 현재 로컬 모델의 `revision`은 null로 기록하고 run fingerprint·실제 가중치 SHA로 식별합니다. Hub revision을 실행했다고 꾸며 쓰지 않습니다. 전처리 버전은 `aigent-5b67b78-nfc-whitespace-sep-128`, max_length는 128입니다.

가중치 SHA-256: `a41985276024a5bd85fa8f3100701de3e257d699f8ea1d18653ee18314c33ab8`.

private 예측 파일 SHA-256: `87bd011e593bc207bb99a683d0fb47e3a7376c2d5d3f5fabfce8f25c852365a7`. 원문·profile/talk ID·레코드별 내용 해시는 이 파일에 없으며, 파일 자체도 커밋하지 않았습니다. 예측 후 기준 가중치·정답 위치를 재대조했습니다. 추가한 사전 가중치 동일성 guard와 불일치 거부는 최종 회귀 테스트에서 검증했습니다. 같은 시험셋에 두 번째 전체 추론은 실행하지 않았습니다.

**미완료:** 새로운 독립 Test 확보와 사용 이력 입증, 현재 KoEmoKit의 정식 성능 수치, 지표 담당 함수 연결. 과거 수치를 재현했다고 표시하지 않습니다. 이번에 실행한 것은 기존 시험셋의 실제 예측 공급이며 Accuracy/Macro-F1/Confusion Matrix 계산은 수행하지 않았습니다.

## PR #10 보완: 후보 데이터와 독립 평가 gate 결합

기준 main `d83a315`(PR #8 포함)을 기존 `feature/taxonomy-evaluation-data` 브랜치에 병합한 뒤 검증했습니다. 라벨링 가이드와 공개 예제 35개는 최신 main의 내용을 그대로 유지합니다. 위 508개 테스트와 4,993건 추론은 최초 구현 시의 기록이며, 아래는 gate 결합 보완 후의 검증입니다.

| 확인 항목 | 보완 후 결과 |
| --- | --- |
| 후보 식별 | 전체 CSV 원본 바이트 SHA-256 + `koemokit-candidate-v1` fingerprint |
| fingerprint 범위 | dataset ID·라벨 버전·전체 준비 순서·정답·Aigent 내용 SHA·원래 발화 배열 SHA·official split·profile/talk 키·partition |
| 직렬화 | JSON `ensure_ascii=False`, `sort_keys=True`, `separators=(",", ":")`, `allow_nan=False`, UTF-8 후 SHA-256. 경로·실행 시각 제외 |
| provenance 결합 | `candidate_source_sha256` 필수. 누락/null/형식 오류/실제 CSV와 불일치 차단 |
| 실행 전 검증 | dataset ID·CSV SHA·재계산 fingerprint·라벨/직렬화 버전·기준 모델/명세/가중치 binding 전부 일치해야 함 |
| 파일 변경 감지 | gate 생성, CLI factory 호출 전, 예측 함수 진입 및 완료 직전에 현재 파일 바이트 재검사 |
| 집중 회귀 | **166 passed in 40.89s**: 기존 평가 검증 69개 + 새 gate/selection 검증 97개 |
| 전체 pytest | **605 passed in 159.43s**, skip 없음. 실제 학습 모델 opt-in 테스트 포함 |
| 패키징 | wheel 빌드 후 별도 target에 실제 설치. `python -I`로 설치본의 두 평가 모듈과 새 gate helper import, 소스 checkout 제외·torch 미로딩 확인 |
| 변경 검사 | `git diff --check` 통과, 라벨링 가이드·공개 예제는 origin/main 대비 diff 없음 |

새 테스트는 A→B gate 재사용, 같은 ID의 대화/정답/순서/그룹 정보 변경, gate 생성 후 파일 수정·삭제, provenance 해시 누락/null/형식 오류/불일치, BOM/개행 변경, gate fingerprint·버전·reference binding 변조, bool만 든 gate를 검사합니다. 각 mismatch를 API의 backend 접근 전과 CLI factory 전에서 모두 차단하고 결과 파일 미생성·원문/ID/경로/인증 문자열 미노출을 확인했습니다. 정상 조합의 예측 공급은 제어된 합성 double로 검사했으며 실제 독립 시험 성공으로 계산하지 않습니다. 실행 도중 파일 변경 시 성공 보고서를 거부하는 검사도 포함합니다.

원본 Aigent private loader의 13개 메타데이터 필드와 후보 검색 코드를 대조했습니다. seed/count/evaluated count/fallback의 타입·범위·검색 일관성과 membership의 balance score를 검증합니다. 실제 명세의 `random_state=42`, `candidate_count=200`, `candidate_seed=108`, `evaluated_candidate_count=200`, `balance_score=0.15470457613`, `fallback_used=false`가 통과했습니다. 모델 provenance에 실제 존재하는 선택 필드는 모순을 거부하되, 현재 checkpoint에 없는 선택 필드를 추측해 필수화하지 않습니다.

비공개 원문 58,268건→준비된 48,119건을 다시 대조해 강화된 split 검증과 정확한 membership·정답·모델/가중치 binding을 확인했습니다. 보관한 기존 historical 예측 4,993건의 모든 정답·행 위치·원본 source SHA·run fingerprint·가중치 SHA를 다시 확인했고 예측 파일의 전체 SHA도 그대로였습니다. **같은 Test 전체 추론을 반복하지 않았습니다.** 실제 모델 실행은 기존 opt-in의 2/3발화·전처리·CSV/웹 회귀로 확인했습니다. 전체 historical 실행기의 실제 Test 재추론은 이번 보완에서 미실행입니다.

CSV 바이트 해시는 파일 자체를, candidate fingerprint는 그 파일과 준비된 평가 대상 전체를 함께 식별합니다. BOM·개행도 원본 바이트의 일부입니다. 다른 데이터셋으로 gate를 재사용할 수 없으며 CSV·정답을 변경하면 provenance를 갱신하고 gate를 다시 생성해야 합니다. private 원문·ID·레코드별 해시는 보고서나 커밋에 포함하지 않습니다.

남은 한계는 독립 Test 확보·사용 이력의 완전성·미기록 모델 선택 이력입니다. gate 통과는 인간이 제출한 이력을 증명하지 않으며 `independence_verified=false`를 유지합니다. gate는 서명된 승인 토큰이 아니고 Python 호출자가 모든 입력을 위조하는 상황은 방어하지 않습니다. 파일 재검사는 원자적 잠금이 아니며 완료 전 변경을 발견하면 보고서만 거부합니다. 성능 지표를 추가하거나 새 성능 수치를 주장하지 않았습니다.
