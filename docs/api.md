# Python 예측 API와 mock

UI·CSV·CLI에서 같은 함수를 호출하는 Python 패키지 API입니다. HTTP 서버는 이 단계에 포함하지 않습니다.

현재 구현은 문자열 입력용 mock입니다. MVP의 기본 입력은 HS01·HS02와 선택적 HS03 대화로 결정했으며, 구조화된 대화 입력 API와 실제 모델 어댑터는 다음 변경에서 추가합니다. 지금의 `predict(text)`를 실제 모델의 단일 문장 추론으로 해석하지 마세요.

```python
from dataclasses import asdict
from koemokit import MockPredictor, predict, predict_batch

result = predict("오늘 할 일을 마쳤다.")
print(asdict(result))

rows = predict_batch(["첫 문장", "두 번째 문장"])
# CSV에 넣을 수 있는 dict 목록
records = [asdict(row) for row in rows]

# 특정 감정의 UI 상태를 재현
result = predict("화면 테스트", predictor=MockPredictor(fixed_label="무기력"))
```

## 공통 결과

| 필드 | 타입 | 의미 |
| --- | --- | --- |
| text | str | 공백을 포함한 원래 입력 |
| label | str | 예측 라벨 |
| confidence | float 또는 None | 실제 모델 점수. mock에서는 항상 None |
| model_id | str | mock-v1 또는 실제 모델 식별자 |
| is_mock | bool | mock 결과 여부 |
| label_set_version | str | 라벨 정의 버전. 현재 remind-coarse-v2 |

기존 `Prediction(text, label, confidence)` 호출은 그대로 사용할 수 있습니다. 외부 어댑터는 `model_id`와 `label_set_version`을 명시해야 합니다.

## mock 동작

- 모델 다운로드나 외부 API 요청 없이 실행됩니다.
- 입력의 앞뒤 공백을 제외한 문자열의 SHA-256으로 임시 라벨을 고릅니다.
- 같은 입력은 프로세스를 다시 실행해도 같은 결과가 나옵니다.
- 문장의 감정을 이해하지 않습니다. 성능 평가용으로 사용하지 않습니다.
- 화면에서는 `is_mock=True`일 때 mock 표시를 하고 confidence는 `—`로 보여 주세요. None을 0으로 바꾸거나 실제 예측 확률 그래프로 표시하지 않습니다.
- 라벨은 taxonomy-v2와 같은 분노·기쁨·불안·당황·슬픔·무기력을 유지합니다. mock이 고른 라벨 자체는 합성 결과입니다.

## 입력 및 오류 규칙

- `predict()`는 비어 있지 않은 문자열 한 개를 받습니다.
- 문자열이 아니면 `TypeError`, 빈 입력·공백만 있는 입력·2,000자 초과 입력은 `ValueError`입니다.
- `predict_batch()`는 리스트·튜플 등 문자열의 sequence를 최대 256개 받습니다. 빈 리스트는 `[]`를 반환합니다.
- pandas Series는 `.tolist()`로 변환합니다. 큰 CSV는 256개 이하로 나눠 호출합니다.
- 배치는 순서와 중복 행을 유지합니다. 잘못된 행은 `texts[행번호]`가 포함된 오류로 알립니다(0부터 시작).
- 모든 행의 입력 검사를 마친 후 예측을 시작합니다. 추론 중 오류는 그대로 전파되며 부분 결과를 반환하지 않습니다.
- 실제 모델 호출에 실패했을 때 mock으로 자동 전환하지 않습니다.

## 실제 모델로 교체하기

`EmotionPredictor`는 `predict(text: str) -> Prediction`을 제공하는 인터페이스입니다. 실제 모델 어댑터를 한 번 로드한 뒤 `predict(text, predictor=adapter)` 또는 `predict_batch(texts, predictor=adapter)`로 전달합니다. 현재 실제 어댑터 구현은 포함하지 않았습니다.

기존 Aigent 모델은 HS01·HS02와 선택적 HS03을 구분자로 묶고 최대 128토큰으로 처리합니다. 단일 문장 입력으로 바꾸기 전에 학습 전처리와 입력 차이를 검증해야 합니다. 자세한 조사 결과는 [모델 검토](model_review.md)를 참고하세요.

우선 연결 대상은 `edgar1019/aigent-emotion-taxonomy-v2`입니다. 로컬 감정 모델과 설정·학습 식별값이 일치함을 확인했습니다. 이 Hugging Face 저장소는 비공개입니다.

`edgar1019/aigent-stage2-burnout-multilabel-v1`은 여러 번아웃 신호의 독립적인 확률을 내는 별도 태스크이며 이번 MVP에서 제외합니다.

## 실행 확인

```bash
python -m pip install --no-deps -e .
python -c "from koemokit import predict; print(predict('안녕하세요'))"
python -m pytest
```

mock API 자체는 표준 라이브러리만 사용합니다. Streamlit/pandas 기능까지 사용하려면 README의 전체 설치 명령을 사용하세요.
