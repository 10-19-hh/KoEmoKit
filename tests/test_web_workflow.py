"""Upload-to-download integration with local, explicitly injected predictors."""

from dataclasses import FrozenInstanceError
from io import BytesIO
import json
import sys
from types import ModuleType

import pytest

from koemokit import api, web_workflow
from koemokit.batch import PredictionError
from koemokit.csv_io import CSVValidationError, csv_bytes
from koemokit.dialogue_batch import read_dialogue_results_csv
from koemokit.predictors import MockPredictor
from koemokit.schema import ConversationInput, EMOTION_LABELS, LABEL_SET_VERSION, Prediction
from koemokit.web_workflow import (
    PredictorConfigurationError,
    analyze_dialogue_upload,
    load_conversation_predictor,
)


class RecordingPredictor:
    def __init__(self):
        self.calls = []

    def predict_conversation(self, conversation):
        self.calls.append(conversation)
        index = (len(self.calls) - 1) % 3
        if index == 0:
            return Prediction(
                conversation.text, "기쁨", 0.83,
                model_id="fixture-provider", is_mock=False,
            )
        if index == 1:
            return {
                "text": conversation.text, "label": "슬픔", "confidence": None,
                "needs_review": True, "model_id": "fixture-provider",
                "is_mock": False, "label_set_version": LABEL_SET_VERSION,
            }
        return {
            "text": conversation.text, "label": "불안", "confidence": 0.6,
            "needs_review": False,
        }


@pytest.fixture
def rows():
    return [
        {"id": "001", "hs01": "내일 발표가 있어.", "hs02": "실수할까 봐 걱정돼.",
         "hs03": "그래서 여러 번 확인했어.", "note": "NA", "text": "원본 부가 컬럼"},
        {"id": "002", "hs01": '첫 줄\n"다음 줄"', "hs02": "  준비를 끝냈어.  ",
         "hs03": "", "note": "False", "text": "001"},
        {"id": "003", "hs01": "내일 발표가 있어.", "hs02": "실수할까 봐 걱정돼.",
         "hs03": "그래서 여러 번 확인했어.", "note": "001", "text": "NA"},
    ]


def forbid_mock(monkeypatch):
    def forbidden():
        pytest.fail("A supplied provider was silently replaced with Mock")

    monkeypatch.setattr(web_workflow, "create_mock_conversation_analyzer", forbidden)


def test_absent_setting_explicitly_selects_mock():
    predictor = load_conversation_predictor()
    assert isinstance(predictor, MockPredictor)
    result = predictor.predict_conversation(ConversationInput("하나", "둘"))
    assert result.is_mock is True
    assert result.model_id == "mock-conversation-v1"
    assert result.confidence is None


def test_trusted_factory_setting_replaces_mock(monkeypatch):
    forbid_mock(monkeypatch)
    predictor = RecordingPredictor()
    module = ModuleType("local_web_test_provider")
    module.build = lambda: predictor
    monkeypatch.setitem(sys.modules, module.__name__, module)
    assert load_conversation_predictor(f"{module.__name__}:build") is predictor


@pytest.mark.parametrize("setting", [
    "", " ", "module", ":build", "module:", "module:build:extra",
    "module:build.member", " module:build", 7,
])
def test_explicit_malformed_setting_never_selects_mock(setting, monkeypatch):
    forbid_mock(monkeypatch)
    with pytest.raises(PredictorConfigurationError) as caught:
        load_conversation_predictor(setting)
    assert str(caught.value) == "분석기 설정을 확인해 주세요."
    assert isinstance(caught.value, ValueError)
    assert caught.value.__cause__ is not None


@pytest.mark.parametrize("failure", ["import", "missing", "not_callable", "method", "factory"])
def test_factory_failure_is_safe_and_keeps_cause(failure, monkeypatch):
    forbid_mock(monkeypatch)
    secret_error = RuntimeError("C:/private/token=secret could not be opened")
    module = ModuleType("local_web_broken_provider")
    if failure == "import":
        def import_failure(name):
            raise secret_error
        monkeypatch.setattr(web_workflow.importlib, "import_module", import_failure)
    elif failure == "not_callable":
        module.build = object()
    elif failure == "method":
        module.build = lambda: type("TextOnly", (), {"predict_conversation": None})()
    elif failure == "factory":
        def build_failure():
            raise secret_error
        module.build = build_failure
    monkeypatch.setitem(sys.modules, module.__name__, module)
    with pytest.raises(PredictorConfigurationError) as caught:
        load_conversation_predictor(f"{module.__name__}:build")
    assert str(caught.value) == "분석기 설정을 확인해 주세요."
    assert caught.value.__cause__ is not None
    if failure in {"import", "factory"}:
        assert caught.value.__cause__ is secret_error
    assert "private" not in str(caught.value)
    assert "secret" not in str(caught.value)


@pytest.mark.parametrize("encoding", ["utf-8-sig", "cp949"])
def test_completed_report_preserves_input_and_download_types(rows, encoding):
    predictor = RecordingPredictor()
    data = csv_bytes(rows).decode("utf-8-sig").encode(encoding)
    report = analyze_dialogue_upload(data, predictor, encoding=encoding)
    assert predictor.calls == [
        ConversationInput(row["hs01"], row["hs02"], row["hs03"]) for row in rows
    ]
    assert len(report.results) == len(rows)
    for original, result in zip(rows, report.results):
        assert {key: result[key] for key in original} == original
    assert report.summary["total"] == 3
    assert report.summary["review"] == {"required": 1, "not_required": 1, "unknown": 1}
    assert [entry["emotion"] for entry in report.summary["emotions"]] == list(EMOTION_LABELS)
    assert sum(entry["count"] for entry in report.summary["emotions"]) == 3
    assert report.results[0]["needs_review"] is None
    assert report.results[1]["confidence"] is None
    assert report.results[1]["needs_review"] is True
    assert report.results[1]["is_mock"] is False
    assert report.results[2]["is_mock"] is None
    assert report.results[2]["model_id"] is None
    assert report.results[2]["label_set_version"] is None
    assert report.results[2]["needs_review"] is False
    assert report.csv_data.startswith(b"\xef\xbb\xbf")
    assert read_dialogue_results_csv(BytesIO(report.csv_data), labels=EMOTION_LABELS) == report.results
    assert json.loads(report.json_data) == {"results": report.results, "summary": report.summary}
    with pytest.raises(FrozenInstanceError):
        report.csv_data = b"replaced"


def test_missing_optional_turn_and_mock_unknown_review_are_preserved():
    rows = [{"id": "001", "hs01": "하나", "hs02": "둘"}]
    report = analyze_dialogue_upload(csv_bytes(rows), load_conversation_predictor())
    assert "hs03" not in report.results[0]
    assert "text" not in report.results[0]
    assert report.results[0]["is_mock"] is True
    assert report.results[0]["confidence"] is report.results[0]["needs_review"] is None
    assert report.summary["review"] == {"required": 0, "not_required": 0, "unknown": 1}


def test_upload_uses_shared_batch_api_in_bounded_groups(monkeypatch):
    calls = []
    original = api.predict_conversations

    def batch(conversations, *, predictor=None):
        calls.append(list(conversations))
        return original(conversations, predictor=predictor)

    monkeypatch.setattr(api, "predict_conversations", batch)
    rows = [{"id": f"{number:03}", "hs01": "하나", "hs02": "둘"} for number in range(65)]
    predictor = RecordingPredictor()
    report = analyze_dialogue_upload(csv_bytes(rows), predictor)
    assert [len(group) for group in calls] == [32, 32, 1]
    assert len(predictor.calls) == len(report.results) == 65


@pytest.mark.parametrize("data", [
    b"", b"id,hs01\n001,first\n", b"id,hs01,hs02\n001,first,\n",
    b"id,hs01,hs02\n001,first,second\n001,third,fourth\n",
    b'id,hs01,hs02\n001,first,second\n002,"unfinished,third\n',
    b"id,hs01,hs02,emotion\n001,first,second,label\n",
])
def test_invalid_upload_fails_before_any_prediction(data):
    predictor = RecordingPredictor()
    with pytest.raises(CSVValidationError):
        analyze_dialogue_upload(data, predictor)
    assert predictor.calls == []


def test_provider_failure_propagates_without_mock_or_partial_report(rows, monkeypatch):
    forbid_mock(monkeypatch)
    cause = RuntimeError("provider unavailable")

    class FailingProvider:
        def __init__(self):
            self.calls = 0

        def predict_conversation(self, conversation):
            self.calls += 1
            if self.calls == 2:
                raise cause
            return Prediction(conversation.text, "기쁨", model_id="fixture", is_mock=False)

    predictor = FailingProvider()
    with pytest.raises(PredictionError) as caught:
        analyze_dialogue_upload(csv_bytes(rows), predictor)
    assert caught.value.__cause__ is cause
    assert predictor.calls == 2


def test_unknown_provider_label_rejected_instead_of_added_to_summary(rows):
    class WrongLabels:
        def predict_conversation(self, conversation):
            return Prediction(conversation.text, "unagreed label")

    with pytest.raises(PredictionError):
        analyze_dialogue_upload(csv_bytes(rows), WrongLabels())
