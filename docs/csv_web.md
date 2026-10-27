# CSV 업로드·분석·다운로드 화면

`app/csv_app.py`는 대화 CSV의 입력 미리보기, 공통 대화 API 분석, 결과 표·감정 분포와 CSV/JSON 다운로드를 제공하는 독립 Streamlit 화면입니다. 기존 웹 시작 파일과 함께 두고, 웹 담당자가 같은 데이터 흐름을 재사용할 수 있도록 업로드 처리는 `koemokit.web_workflow`에 분리했습니다.

대화 CSV 분석·저장 기능을 포함한 PR #5를 기반으로 합니다. 기본 분석기는 팀 대화 Mock이며, 실제 모델은 서버의 factory 설정으로 연결합니다.

## 실행

저장소 루트에서 설치하고 실행합니다.

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m streamlit run app/csv_app.py --server.address 127.0.0.1 --server.port 8501 --server.maxUploadSize 20
```

브라우저에서 `http://127.0.0.1:8501`을 엽니다. 기본 웹 시작 파일은 별도로 `streamlit run app/streamlit_app.py`로 실행할 수 있습니다.

## 사용하는 순서

1. 왼쪽에서 **CSV 업로드** 또는 **예제로 시작**을 선택합니다.
2. 파일 인코딩을 고릅니다. 기본은 UTF-8/BOM, CP949 파일은 CP949를 선택합니다.
3. 입력 미리보기와 대화 수를 확인하고 **대화 분석하기**를 누릅니다.
4. 대화별 결과, 감정별 개수·비율, 검토 상태를 확인합니다.
5. **CSV 다운로드** 또는 **JSON 다운로드**로 전체 결과를 받습니다.

예제 CSV 받기 버튼으로 입력 형식에 맞는 파일을 내려받을 수 있습니다. 미리보기는 최대 50행을 표시하지만 분석은 입력 전체를 사용합니다. 파일은 최대 20 MiB, 데이터는 최대 100,000행이며 필수 `id,hs01,hs02`와 선택 `hs03` 규칙을 검사합니다. 같은 사용자의 순서 있는 발화만 넣으며 한 행당 결과 한 건이 대응합니다. 자세한 입력 규칙은 [대화 CSV 안내](dialogue_csv.md)를 따릅니다.

## 표시와 결과 보존

- Mock 사용 여부를 화면과 각 결과 행에 표시합니다. Mock의 감정값은 연동 확인용 가상 결과입니다.
- 없는 예측 점수는 `—`로 표시합니다. `None`을 실제 확률이나 0%로 바꾸지 않습니다.
- 검토 여부의 `None`은 미판정, `True`는 필요, `False`는 불필요로 구분합니다.
- 예측기가 가상 분석 여부를 주지 않으면 유형 미확인으로 표시합니다.
- 화면의 점수·비율은 표시용이고, 다운로드는 원래 ID·각 발화·추가 컬럼과 결과 여섯 컬럼을 보존합니다.
- 파일·입력 모드·인코딩·서버 분석기 설정이 바뀌면 이전 결과와 다운로드를 지웁니다. 잘못된 새 파일에서 예전 분석 결과를 보여주지 않습니다.
- 일반 화면 재실행이나 다운로드 버튼 클릭만으로 다시 분석하지 않습니다.

## 실제 모델 교체 — 서버 설정

공통 대화 계약을 구현한 실제 예측기를 반환하는 **서버의 신뢰하는 로컬 factory**를 사용합니다. factory는 인자 없이 호출 가능해야 하고, 반환 객체는 다음 메서드를 제공해야 합니다.

```text
predict_conversation(conversation: ConversationInput) -> Prediction
```

모델 담당의 실제 모듈이 준비되면 서버를 시작하기 전에 설정합니다. 아래 `my_adapter:create_predictor`는 실제 모듈·함수 경로로 교체할 예시 이름입니다.

```powershell
$env:KOEMOKIT_PREDICTOR_FACTORY = "my_adapter:create_predictor"
.\.venv\Scripts\python.exe -m streamlit run app/csv_app.py --server.address 127.0.0.1 --server.port 8501 --server.maxUploadSize 20
```

환경 변수를 지정하지 않을 때만 기본 Mock을 사용합니다. 빈 값·잘못된 경로·모델 로딩 실패·잘못된 인터페이스는 오류로 표시하며 Mock으로 자동 대체하지 않습니다. 사용자에게 factory 경로나 자격 증명을 입력받는 웹 폼은 없습니다. 실제 가중치 접근, 학습 전처리·토큰화와 모델의 명시적인 로딩은 해당 factory 및 모델 어댑터에서 구현합니다.

분석기는 첫 분석 요청 때 생성하고 같은 브라우저 세션에서 설정이 같으면 재사용합니다. 전역 공유 모델 캐시는 사용하지 않습니다. 서버 설정을 바꾸면 서버를 다시 실행합니다. 결과 유형은 설정 이름으로 단정하지 않고 반환된 `is_mock`, `model_id` 값으로 표시합니다.

## 웹 담당이 재사용할 함수

```python
from koemokit.web_workflow import (
    analyze_dialogue_upload, load_conversation_predictor,
)

predictor = load_conversation_predictor()  # 명시적 기본 Mock
report = analyze_dialogue_upload(uploaded_file.getvalue(), predictor)

table = report.results
summary = report.summary
csv_download = report.csv_data
json_download = report.json_data
```

`DialogueReport`의 네 값은 같은 분석 결과에서 생성됩니다. `summary`는 `total`, `emotions`, `review`를 담습니다. 감정 비율은 0~1이므로 화면에서 백분율로 바꿉니다. 입력·모델·결과 검증에 실패하면 report를 반환하지 않으며 부분 결과를 다운로드하지 않습니다.

## 다음 통합 작업

- PR #5 분석·저장 기능과 이 CSV 화면을 검토 후 팀 최종 코드에 반영합니다.
- 웹 담당이 기존 화면에 이 함수와 표시 흐름을 연결합니다.
- 모델 담당이 실제 대화 예측기 factory와 접근 방법을 제공하면, 같은 업로드 파일로 로딩·분석·원문 보존·결과 다운로드를 확인합니다.

현재 화면과 기본 검증은 팀 공통 Mock 기준이며 실제 학습 모델의 추론 성능을 검증했다는 뜻은 아닙니다.

## 검증

- Windows / Python 3.11.9 / Streamlit 1.66.1에서 전체 테스트 **356개 통과**. 업로드 처리 28개와 웹 AppTest 14개를 추가했습니다.
- UTF-8·CP949 업로드, 입력 오류, 분석기 설정·추론 오류, 이전 결과 제거, 다운로드 시 재분석 방지를 확인했습니다.
- 브라우저에서 예제 3행 분석·표·통계·CSV/JSON 다운로드를 확인했고, 내려받은 두 파일의 결과가 일치했습니다.
- 별도 임시 경로에서 wheel을 빌드·설치하고, 설치된 모듈의 업로드 분석·원본 셀 보존·CSV 재읽기·JSON·통계 일치를 확인했습니다.
- 브라우저 자동화의 로컬 파일 선택은 확장 프로그램의 파일 URL 권한 제한으로 수행하지 못했습니다. 업로드 위젯의 실제 파일 입력과 분석 흐름은 AppTest로 확인했습니다.
- Streamlit 내부 차트 처리에서 pandas 사용 중단 예정 경고 9건이 발생했으며 테스트 실패는 없습니다.

## 참고 API

- [Streamlit 파일 업로드](https://docs.streamlit.io/develop/api-reference/widgets/st.file_uploader)
- [Streamlit AppTest](https://docs.streamlit.io/develop/api-reference/app-testing/st.testing.v1.apptest)
