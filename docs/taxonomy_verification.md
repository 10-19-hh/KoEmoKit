# taxonomy 어댑터 검증 기록 — 2026-10-28

기준 main: `2cb6fc6` (PR #6 병합). **실제 학습 가중치 추론을 실행했습니다.** 모든 입력은 직접 작성한 합성 예제이며, AI Hub 원본이나 독립 성능 시험 데이터는 사용하지 않았습니다.

## 실행 환경과 모델 식별

| 항목 | 실제 사용 값 |
| --- | --- |
| 실행 환경 | Windows, Python 3.14.3, CPU |
| torch | `2.12.0+cpu` |
| transformers | `4.57.6` |
| Streamlit / pandas | `1.66.1` / `3.0.3` |
| Hub ID | `edgar1019/aigent-emotion-taxonomy-v2` |
| Hub revision | `3b54fc9fd521f7fc92f58e814368b35477847554` |
| 모델 버전 | `klue-roberta-remind-coarse-v2` |
| 라벨 버전 | `remind-coarse-v2` |
| Run fingerprint | `7f383c6802063777140abfa732eee57d8cec8b01eb526f72c152feb20ceb6f3c` |
| 전처리 버전 | `aigent-5b67b78-nfc-whitespace-sep-128` |

로컬 artifact 루트(`model/` + `tokenizer/`)와 Hub ID 직접 로딩을 모두 실행했습니다. Hub 접근 권한은 실행 환경의 기존 인증으로 확보되어 있었으며 토큰을 읽어 출력하거나 코드·보고서에 기록하지 않았습니다. 모델 ID의 revision은 위 commit으로 고정했습니다.

`model.safetensors`의 로컬 SHA-256은 Hub의 해당 revision LFS SHA-256과 일치했습니다. 두 경로의 모델 ID에는 각각 run fingerprint와 Hub commit이 들어가므로 식별자 문자열은 다르지만, 아래 두 입력의 라벨·점수는 같았습니다.

| 입력 | 결과 | top-1 softmax 점수 |
| --- | --- | --- |
| `내일 발표가 있어.` / `실수할까 봐 계속 걱정돼.` | 불안 | `0.9474815130233765` |
| `프로젝트를 끝냈어.` / `마음이 가벼워.` / `이제 좀 쉬려고.` | 기쁨 | `0.9965983033180237` |

이 결과는 소량 합성 예제의 실제 추론 확인이며 정확도나 일반화 성능 수치가 아닙니다.

## Artifact SHA-256

가중치·토크나이저 자체를 저장소에 넣지 않고 실행에 사용한 파일의 해시만 기록합니다.

| 로컬 artifact 내 상대 경로 | SHA-256 |
| --- | --- |
| `model/model.safetensors` | `a41985276024a5bd85fa8f3100701de3e257d699f8ea1d18653ee18314c33ab8` |
| `model/config.json` | `b3e25a59c1155ed9fd46d736cd13b2a8ed725be81d1a06cf4b3ca17936e0e896` |
| `tokenizer/tokenizer.json` | `eb59c6c5759211e1d1cfbd8a96a8ddd157981f1a43b5c6e17e6ce4f9d0c627bf` |
| `tokenizer/tokenizer_config.json` | `e4ac45e7679c783ff5c5a5f9c1ed12c1c5fb86eda7f160b0c68a43d300ff6c91` |
| `tokenizer/vocab.txt` | `1ad4978b5dbe269dcc402a3c6eb71ceab21d712bca3b7d3b9994845e54cdcb39` |
| `tokenizer/special_tokens_map.json` | `a627d4e20da5e9482f6a08f667ead8809ff9a22dbf6284b91dacd57f217b4555` |
| `run_config.json` | `c301476959ae3f3de1ed2ff78ee48ad1875d2f772a738010201cb1e407b30127` |
| `label_classes.json` | `b4584d3f4e511794356320cf69f61cd09c785e7876dc3ea8086f22bc3866618d` |

## Aigent 원본과의 비교

기준은 [Aigent commit 5b67b78197f68e38c403cb2fad48ea87d537f537](https://github.com/musicmalgon/Aigent/tree/5b67b78197f68e38c403cb2fad48ea87d537f537)입니다. 검토한 원본의 `normalize_text`, `_join_transformer_turns`, `transformer_inference_text` 함수를 검증 환경에서 실행하고, 같은 저장된 tokenizer/model에 넣는 직접 추론 경로와 비교했습니다. 원본 코드는 KoEmoKit에 복사하지 않았습니다.

| 경우 | 토큰 수 | 정규화 문자열·전체 토큰 텐서·top-1 라벨 | top-1 점수 절대 차이 |
| --- | --- | --- | --- |
| 분해된 한글 NFC·개행/탭, 2발화 | 7 | 일치 | `0.0` |
| 개행을 포함한 3발화 | 10 | 일치 | `0.0` |
| 공백만 있는 hs03 | 7 | 일치 | `0.0` |
| 긴 3발화, 오른쪽 절단 | 128 | 일치 | `0.0` |
| 한국어 2발화 합성 예제 | 16 | 일치 | `0.0` |

원본 파일 UTF-8 내용의 SHA-256:

- `emotion_dataset.py`: `0999c198fd6ce74d95671d69acb560eb0ad4c6227f634e985132b8b4bc8049d0`
- `transformer_dataset.py`: `9b271b526897ea9f239e2a50b89199eda39d1c2708984a4d5fc6ecdffb5267b4`

## 자동 테스트와 통합 확인

- 최초 어댑터 구현 검증(2026-10-28): **418 passed in 74.75s**, skip 없음. 리뷰 반영 후 모델 출처·로컬 가중치 식별 회귀 테스트 6개를 추가하고 Windows 경로 기대값을 `Path` 기반으로 수정했습니다. **최종 재검증: 424 passed in 89.55s**, skip 없음. 기존 356개 + 어댑터 단위 64개 + 체크포인트/실제 모델 통합 4개이며 실제 학습 가중치 경로를 명시한 결과입니다.
- 실제 모델 테스트는 `KOEMOKIT_TEST_MODEL_PATH`를 명시하여 실행했습니다. 일반 환경에서는 해당 테스트가 명시적으로 skip됩니다.
- Aigent 전처리 golden case, 여섯 ID/라벨, softmax, 원문 echo, 2·3발화, 빈 hs03, 긴 입력의 128토큰 절단을 확인했습니다.
- 잘못된 config/라벨 순서/학습 sidecar, missing classifier 가중치, 사용할 수 없는 장치, 접근·로딩·추론 실패를 확인했습니다. Mock 대체는 없습니다.
- 실제 로컬 모델 factory를 사용한 **별도 CLI 프로세스**의 단건 CSV·배치 JSON과 웹 공통 `analyze_dialogue_upload()`의 결과가 일치했습니다. 공개 예제 3행의 ID·각 발화·순서·추가 컬럼·점수·모델 정보를 보존하고 다운로드 CSV 재읽기·JSON 통계를 확인했습니다.
- 기존 Mock/API·문장/대화 CSV·CLI·Streamlit AppTest 회귀 테스트가 통과했습니다. 실제 모델로 브라우저 파일 선택부터 다운로드 클릭까지 수동 조작한 검증은 수행하지 않았습니다. 실제 모델의 웹 확인 범위는 기존 화면이 사용하는 factory·업로드 처리·다운로드 생성 함수입니다.
- 별도 smoke 실행기로 실제 2·3발화 추론과 공개 CSV 3행의 CSV/JSON 왕복·파일 해시 보고서를 생성했습니다. `pip check` 통과.
- wheel 빌드 성공. 빌드한 wheel에서 어댑터와 Factory import, `model` 선택 의존성 metadata, torch/transformers를 import하지 않는 생성자 동작을 확인했습니다. `git diff --check` 통과.

독립 시험 데이터 Accuracy/Macro-F1, GPU/MPS 실행, 원본 Aigent HTTP 서버 전체 실행과 기권 정책 비교는 이번에 수행하지 않았습니다. 기권 정책·API 차이는 [어댑터 안내](taxonomy_adapter.md)에 설명했습니다.
