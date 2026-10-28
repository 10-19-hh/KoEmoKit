# 대화 API 공통 규격

확정일: 2026-10-27. 이 문서의 타입과 함수는 코드·mock으로 구현했습니다. 실제 모델은 [taxonomy 어댑터와 Factory](taxonomy_adapter.md)를 통해 명시적으로 로드해 연결합니다.

## 이름과 import 경로

모두 `koemokit`에서 import합니다.

```python
from koemokit import (
    ConversationInput, MockPredictor, Prediction,
    predict_conversation, predict_conversations,
)
```

```text
ConversationInput(hs01: str, hs02: str, hs03: str | None = None)

predict_conversation(
    conversation: ConversationInput, *, predictor=None
) -> Prediction

predict_conversations(
    conversations: Sequence[ConversationInput], *, predictor=None
) -> list[Prediction]
```

`predictor`에는 `predict_conversation(conversation: ConversationInput) -> Prediction` 메서드를 가진 객체를 전달합니다. 생략하면 `MockPredictor()`를 사용하며 결과에 mock임을 표시합니다. 실제 예측기의 오류를 mock으로 자동 대체하지 않습니다.

## 입력 계약

| 필드 | 규칙 |
| --- | --- |
| hs01 | 필수 str, 빈 문자열·공백만 있는 값 금지, 원래 값 기준 최대 2,000자 |
| hs02 | 필수 str, 빈 문자열·공백만 있는 값 금지, 원래 값 기준 최대 2,000자 |
| hs03 | 선택 str 또는 None, 최대 2,000자. None·빈 문자열·공백만 있는 값은 세 번째 발화 없음으로 처리 |

객체 생성 시 검사합니다. 필드 타입이 잘못되면 `TypeError`, 필수 발화가 비었거나 길이를 초과하면 `ValueError`이며 오류에 필드 이름이 포함됩니다. 객체는 불변이고 원래 필드 값을 바꾸지 않습니다. 빈 hs03도 원본 필드에는 그대로 남고 `turns`에서는 제외됩니다.

- `conversation.turns`: 실제 존재하는 발화를 순서대로 담은 tuple입니다. 원래 문자열과 내부 줄바꿈·공백을 보존합니다.
- `conversation.text`: `turns`를 줄바꿈 하나(`\n`)로 연결한 표시·결과 검사용 문자열입니다.
- 배치는 리스트·튜플 등 sequence로 전달하며 최대 256건입니다. 빈 리스트는 `[]`, 순서와 동일 내용의 중복은 그대로 유지합니다.
- 배치 원소는 `ConversationInput`이어야 합니다. 잘못된 원소는 `conversations[인덱스]`(0부터 시작)를 포함한 오류로 알리고 예측 전에 전체 원소를 검사합니다.
- 현재 배치 함수는 전달된 예측기의 단건 대화 메서드를 순서대로 호출합니다. 추론 중 오류는 전파되며 부분 결과를 반환하지 않습니다.

## 결과 계약

기존 `Prediction`의 6필드를 유지합니다.

| 필드 | 대화 API 규칙 |
| --- | --- |
| text | conversation.text와 같은 표시·결과 검사용 문자열 |
| label | 분노·기쁨·불안·당황·슬픔·무기력 중 하나 |
| confidence | 모델 점수 또는 None. mock은 항상 None |
| model_id | 대화 mock은 mock-conversation-v1 |
| is_mock | 대화 mock은 True |
| label_set_version | remind-coarse-v2 |

`text`는 입력 발화를 복원하거나 토크나이저 입력을 만드는 용도로 사용하지 않습니다. 내부 줄바꿈이 있는 발화는 표시 문자열만으로 경계를 구분할 수 없습니다. 실제 모델 어댑터에는 `ConversationInput` 원본을 그대로 넘기고, 어댑터에서 학습 시 정규화·실제 토크나이저 구분자·128토큰 정책을 적용해야 합니다. 이번 mock은 모델 전처리를 재현하지 않습니다.

## 호출 예제

```python
from koemokit import (
    ConversationInput, MockPredictor,
    predict_conversation, predict_conversations,
)

first = ConversationInput(hs01="오늘 프로젝트를 끝냈어.", hs02="마음이 가벼워.")
second = ConversationInput(
    hs01="내일 발표가 있어.", hs02="실수할까 봐 걱정돼.", hs03="준비를 더 해보려고.",
)
mock = MockPredictor()

one = predict_conversation(first, predictor=mock)
many = predict_conversations([first, second, first], predictor=mock)
assert many[0] == one == many[2]
assert one.is_mock is True and one.confidence is None
assert one.text == first.text
```

## CSV 연결 기준

- 대화 CSV 필수 열은 `id,hs01,hs02`, 선택 열은 `hs03`입니다. hs03 열 누락과 빈 셀은 모두 허용합니다.
- `id`는 CSV 레이어에서 관리하며 대화 API 입력 타입에 포함하지 않습니다. 중복 ID는 오류, 동일 발화 내용은 중복 허용입니다.
- 기존 `id,text` CSV와 기존 `predict`/`predict_batch` 기능은 유지합니다. 대화를 기존 문자열 API로 이어 붙여 호출하지 않습니다.
- 원래 id·hs01·hs02·hs03·행 순서·추가 컬럼을 보존합니다. 모델 결과의 text를 발화 필드 대신 저장하거나 원문 컬럼을 덮어쓰지 않습니다.
- 각 행에서 `ConversationInput`을 생성하고 오류에 CSV 행 위치를 덧붙입니다. 입력 검사가 끝난 후 256건 이하로 나누어 `predict_conversations()`를 호출합니다. 기존 기본 크기 32를 유지해도 됩니다.
- 결과 검사는 `normalize_prediction(prediction, text=conversation.text)`로 연결할 수 있습니다. 반환된 여섯 결과 컬럼을 원래 CSV 행 뒤에 붙입니다.
- 결과 컬럼은 기존 `emotion,confidence,needs_review,model_id,is_mock,label_set_version`을 유지합니다. 기존 결과 컬럼과 충돌하면 오류로 처리합니다.
- 공통 Prediction에 검토 여부가 없으므로, 별도 기준을 지정하지 않은 대화 mock 결과의 needs_review도 None입니다. confidence None을 0이나 실제 예측 확률로 바꾸지 않습니다.

CSV·CLI의 대화 모드는 [대화 CSV 안내](dialogue_csv.md)의 `analyze_dialogue_rows()`와 `--input-format dialogue`로 연결합니다. 원래 발화를 보존하고 대화 한 건당 결과 한 건을 반환하며, 단건·배치 분석과 CSV/JSON 저장을 지원합니다. 웹 담당은 이 함수를 사용해 업로드·표시·다운로드 흐름을 연결합니다. 실제 모델 로드·전처리·추론과 통합 테스트는 모델 담당 작업입니다.
