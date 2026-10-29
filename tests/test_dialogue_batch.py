"""Dialogue CSV analysis contracts, using only local predictors and fixtures."""

import copy
import io
import json

import pytest

from koemokit import api
from koemokit.batch import PredictionError, RESULT_COLUMNS
from koemokit.csv_io import CSVValidationError, csv_bytes, write_csv
from koemokit.dialogue_batch import (
    analyze_dialogue_rows,
    conversations_from_rows,
    dialogue_results_json_bytes,
    read_dialogue_results_csv,
    summarize_dialogue_results,
    validate_dialogue_results,
)
from koemokit.predictors import MockPredictor
from koemokit.schema import ConversationInput, LABEL_SET_VERSION, Prediction


class RecordingPredictor:
    def __init__(self):
        self.calls = []

    def predict_conversation(self, conversation):
        self.calls.append(conversation)
        return Prediction(
            conversation.text, "기쁨", 0.8,
            model_id="fixture-conversation", is_mock=False,
        )


@pytest.fixture
def rows():
    return [
        {"id": "001", "hs01": "내일 발표가 있어.",
         "hs02": "실수할까 봐 걱정돼.", "hs03": "계속 확인했어.", "note": "NA"},
        {"id": "002", "hs01": '첫 줄\n"다음 줄"',
         "hs02": "  준비를 끝냈어.  ", "hs03": "", "note": "False"},
        {"id": "003", "hs01": "내일 발표가 있어.",
         "hs02": "실수할까 봐 걱정돼.", "hs03": "계속 확인했어.", "note": "001"},
    ]


def test_conversion_keeps_turn_boundaries_even_when_display_text_is_equal():
    rows = [
        {"id": "1", "hs01": "가\n나", "hs02": "다"},
        {"id": "2", "hs01": "가", "hs02": "나\n다"},
    ]
    before = copy.deepcopy(rows)
    conversations = conversations_from_rows(rows)
    assert conversations == [ConversationInput("가\n나", "다"), ConversationInput("가", "나\n다")]
    assert conversations[0].text == conversations[1].text
    assert conversations[0].turns != conversations[1].turns
    assert rows == before


def test_real_shared_mock_matches_single_and_chunked_batch_without_text_api(rows, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("The dialogue path called a single-string prediction API")

    monkeypatch.setattr(api, "predict", forbidden)
    monkeypatch.setattr(api, "predict_batch", forbidden)
    monkeypatch.setattr(MockPredictor, "predict", forbidden)
    before = copy.deepcopy(rows)
    single = analyze_dialogue_rows(rows, MockPredictor())
    batch = analyze_dialogue_rows(rows, MockPredictor(), use_batch=True, batch_size=2)
    assert single == batch
    assert [row["id"] for row in single] == ["001", "002", "003"]
    assert single[0]["emotion"] == single[2]["emotion"]
    assert len(single) == len(rows)
    for original, result in zip(rows, single):
        assert {key: result[key] for key in original} == original
        assert list(result) == [*original, *RESULT_COLUMNS]
        assert "text" not in result
        assert result["model_id"] == "mock-conversation-v1"
        assert result["is_mock"] is True
        assert result["confidence"] is result["needs_review"] is None
        assert result["label_set_version"] == LABEL_SET_VERSION
    assert rows == before


def test_each_turn_can_use_full_length_without_old_combined_text_limit():
    row = {"id": "long", "hs01": "가" * 2000, "hs02": "나" * 2000, "hs03": "다" * 2000}
    predictor = RecordingPredictor()
    result = analyze_dialogue_rows([row], predictor)
    assert len(predictor.calls) == len(result) == 1
    assert predictor.calls[0].turns == (row["hs01"], row["hs02"], row["hs03"])
    assert len(predictor.calls[0].text) == 6002


def test_analysis_routes_through_shared_apis_and_respects_batch_chunks(rows, monkeypatch):
    single_calls, batch_calls = [], []
    original_single, original_batch = api.predict_conversation, api.predict_conversations

    def single(conversation, *, predictor=None):
        single_calls.append(conversation)
        return original_single(conversation, predictor=predictor)

    def batch(conversations, *, predictor=None):
        batch_calls.append(list(conversations))
        return original_batch(conversations, predictor=predictor)

    monkeypatch.setattr(api, "predict_conversation", single)
    monkeypatch.setattr(api, "predict_conversations", batch)
    predictor = RecordingPredictor()
    expected = conversations_from_rows(rows)
    analyze_dialogue_rows(rows, predictor)
    assert single_calls == expected
    assert batch_calls == []
    single_calls.clear()
    predictor.calls.clear()
    analyze_dialogue_rows(rows, predictor, use_batch=True, batch_size=2)
    assert single_calls == []
    assert batch_calls == [expected[:2], expected[2:]]
    assert predictor.calls == expected


def test_default_and_maximum_batch_sizes_stay_within_shared_api_limit(monkeypatch):
    sizes = []
    original_batch = api.predict_conversations

    def batch(conversations, *, predictor=None):
        sizes.append(len(conversations))
        return original_batch(conversations, predictor=predictor)

    monkeypatch.setattr(api, "predict_conversations", batch)
    rows = [{"id": str(index), "hs01": "첫", "hs02": "둘"} for index in range(257)]
    predictor = RecordingPredictor()
    assert len(analyze_dialogue_rows(rows[:33], predictor, use_batch=True)) == 33
    assert sizes == [32, 1]
    sizes.clear()
    result = analyze_dialogue_rows(rows, predictor, use_batch=True, batch_size=256)
    assert sizes == [256, 1]
    assert [row["id"] for row in result] == [row["id"] for row in rows]


def test_missing_and_empty_optional_turn_survive_result_roundtrip():
    for optional in ({}, {"hs03": ""}, {"hs03": " \t"}):
        row = {"id": "001", "hs01": "첫 발화", "hs02": "두 번째", **optional}
        predictor = RecordingPredictor()
        result = analyze_dialogue_rows([row], predictor)
        assert predictor.calls[0].hs03 == row.get("hs03")
        assert predictor.calls[0].turns == ("첫 발화", "두 번째")
        assert {key: result[0][key] for key in row} == row
        assert ("hs03" in result[0]) == ("hs03" in row)
        assert read_dialogue_results_csv(io.BytesIO(csv_bytes(result))) == result


def test_unrelated_text_column_is_preserved_and_never_used_as_model_input():
    row = {"id": "007", "hs01": "첫 발화", "hs02": "둘째", "text": "보관용 원본 메모"}
    predictor = RecordingPredictor()
    result = analyze_dialogue_rows([row], predictor)
    assert predictor.calls == [ConversationInput("첫 발화", "둘째")]
    assert result[0]["text"] == row["text"]
    assert read_dialogue_results_csv(io.BytesIO(csv_bytes(result))) == result
    assert json.loads(dialogue_results_json_bytes(result))["results"] == result


@pytest.mark.parametrize("column", RESULT_COLUMNS)
def test_every_reserved_result_column_is_rejected_before_prediction(column):
    predictor = RecordingPredictor()
    row = {"id": "1", "hs01": "첫", "hs02": "둘", column: "old value"}
    with pytest.raises(CSVValidationError):
        analyze_dialogue_rows([row], predictor)
    assert predictor.calls == []


@pytest.mark.parametrize("change", [{"hs02": " "}, {"hs03": "가" * 2001}, {"id": "001"}])
def test_all_rows_are_validated_before_first_prediction(rows, change):
    predictor = RecordingPredictor()
    rows[1].update(change)
    with pytest.raises(CSVValidationError):
        analyze_dialogue_rows(rows, predictor, use_batch=True, batch_size=1)
    assert predictor.calls == []


@pytest.mark.parametrize("options", [
    {"labels": ["기쁨", "기쁨"]},
    {"review_threshold": float("nan")},
    {"use_batch": 1},
    {"batch_size": True},
    {"batch_size": 0},
    {"use_batch": True, "batch_size": 257},
])
def test_invalid_options_are_rejected_before_prediction(rows, options):
    predictor = RecordingPredictor()
    with pytest.raises((ValueError, TypeError)):
        analyze_dialogue_rows(rows, predictor, **options)
    assert predictor.calls == []


def test_explicit_conversation_predictor_is_required(rows):
    class OldTextPredictor:
        def predict(self, text):
            pytest.fail("Old text predictor must not be called")

    with pytest.raises(TypeError):
        analyze_dialogue_rows(rows)
    for predictor in (None, object(), OldTextPredictor()):
        with pytest.raises(TypeError):
            analyze_dialogue_rows(rows, predictor)


def test_empty_input_is_rejected_without_starting_predictor():
    predictor = RecordingPredictor()
    with pytest.raises(CSVValidationError):
        analyze_dialogue_rows([], predictor)
    assert predictor.calls == []


def test_predictor_failure_keeps_cause_and_never_falls_back_to_mock(rows, monkeypatch):
    calls = []

    class BrokenPredictor:
        def predict_conversation(self, conversation):
            calls.append(conversation)
            if len(calls) == 2:
                raise RuntimeError("backend unavailable")
            return Prediction(conversation.text, "기쁨")

    def forbidden(*args, **kwargs):
        pytest.fail("Failure must not trigger a mock prediction")

    monkeypatch.setattr(MockPredictor, "predict_conversation", forbidden)
    with pytest.raises(PredictionError) as error:
        analyze_dialogue_rows(rows, BrokenPredictor(), use_batch=True, batch_size=1)
    assert isinstance(error.value.__cause__, RuntimeError)
    assert str(error.value.__cause__) == "backend unavailable"
    assert len(calls) == 2


def test_batch_result_count_is_checked(rows, monkeypatch):
    monkeypatch.setattr(api, "predict_conversations", lambda *args, **kwargs: [])
    with pytest.raises(PredictionError):
        analyze_dialogue_rows(rows, RecordingPredictor(), use_batch=True)


def test_batch_echo_detects_reordered_results(rows, monkeypatch):
    original_batch = api.predict_conversations

    def reversed_batch(conversations, *, predictor=None):
        return list(reversed(original_batch(conversations, predictor=predictor)))

    # The first and third fixtures are duplicate content; reverse two distinct rows.
    monkeypatch.setattr(api, "predict_conversations", reversed_batch)
    with pytest.raises(PredictionError):
        analyze_dialogue_rows(rows[:2], RecordingPredictor(), use_batch=True)


@pytest.mark.parametrize("fields", [
    {"text": "wrong echo"},
    {"confidence": float("nan")},
    {"confidence": True},
    {"is_mock": "false"},
    {"model_id": " invalid "},
])
def test_malformed_model_output_is_rejected(rows, fields):
    class InvalidPredictor:
        def predict_conversation(self, conversation):
            return {"text": conversation.text, "label": "기쁨", "confidence": 0.5, **fields}

    with pytest.raises(PredictionError):
        analyze_dialogue_rows(rows, InvalidPredictor())


def test_review_threshold_and_explicit_flag_are_kept_per_conversation(rows):
    class ReviewPredictor:
        def __init__(self):
            self.number = 0

        def predict_conversation(self, conversation):
            fields = [{"confidence": 0.4}, {"confidence": 0.5},
                      {"confidence": 0.1, "needs_review": False}][self.number]
            self.number += 1
            return {"text": conversation.text, "label": "기쁨", **fields}

    result = analyze_dialogue_rows(rows, ReviewPredictor(), review_threshold=0.5)
    assert [row["needs_review"] for row in result] == [True, False, False]
    with pytest.raises(PredictionError):
        analyze_dialogue_rows(rows, RecordingPredictor(), labels=["슬픔"])


def test_result_validation_fills_optional_metadata_without_adding_text():
    row = {"id": "01", "hs01": "첫", "hs02": "둘", "emotion": "기쁨",
           "confidence": None, "needs_review": None}
    result = validate_dialogue_results([row])[0]
    assert {key: result[key] for key in row} == row
    assert all(result[key] is None for key in ("model_id", "is_mock", "label_set_version"))
    assert "text" not in result
    assert "model_id" not in row


def test_csv_and_json_roundtrip_preserve_types_metadata_and_summary(rows, tmp_path):
    result = analyze_dialogue_rows(rows, RecordingPredictor())
    result[0].update(confidence=None, needs_review=None, model_id=None,
                     is_mock=None, label_set_version=None)
    result[1].update(confidence=0.25, needs_review=True, is_mock=True)
    result[2].update(confidence=1.0, needs_review=False, is_mock=False)
    path = tmp_path / "대화 결과.csv"
    write_csv(path, result)
    restored = read_dialogue_results_csv(path)
    assert restored == result
    assert isinstance(restored[1]["confidence"], float)
    assert restored[0]["confidence"] is restored[0]["is_mock"] is None
    assert restored[1]["is_mock"] is True
    assert restored[2]["needs_review"] is False
    upload = io.BytesIO(path.read_bytes())
    upload.seek(9)
    assert read_dialogue_results_csv(upload) == restored
    assert upload.tell() == 9 and not upload.closed
    document = json.loads(dialogue_results_json_bytes(restored))
    assert document["results"] == result
    assert document["summary"] == summarize_dialogue_results(result)
    assert all("text" not in row for row in document["results"])
    assert [row["note"] for row in restored] == ["NA", "False", "001"]


@pytest.mark.parametrize("source_kind", ["path", "stream"])
@pytest.mark.parametrize("encoding", ["utf-8-sig", "cp949"])
def test_result_csv_byte_limit_includes_boundary_and_preserves_options_and_cursor(
    rows, tmp_path, source_kind, encoding,
):
    results = analyze_dialogue_rows(rows, RecordingPredictor())
    payload = csv_bytes(results).decode("utf-8-sig").encode(encoding)
    if source_kind == "path":
        source = tmp_path / "results.csv"
        source.write_bytes(payload)
    else:
        source = io.BytesIO(payload)
        source.seek(9)
    assert read_dialogue_results_csv(
        source, encoding=encoding, labels=["기쁨"], max_bytes=len(payload),
    ) == results
    if source_kind == "stream":
        assert source.tell() == 9 and not source.closed
    with pytest.raises(CSVValidationError, match="파일 크기"):
        read_dialogue_results_csv(
            source, encoding=encoding, labels=["기쁨"], max_bytes=len(payload) - 1,
        )
    if source_kind == "stream":
        assert source.tell() == 9 and not source.closed


@pytest.mark.parametrize("limit", [0, -1, True, False, 1.5, "1024", None])
def test_result_csv_rejects_invalid_byte_limits(rows, limit):
    payload = csv_bytes(analyze_dialogue_rows(rows, RecordingPredictor()))
    upload = io.BytesIO(payload)
    upload.seek(9)
    with pytest.raises(ValueError, match="max_bytes"):
        read_dialogue_results_csv(upload, max_bytes=limit)
    assert upload.tell() == 9 and not upload.closed


@pytest.mark.parametrize("field,value", [
    ("confidence", "NaN"), ("needs_review", "yes"), ("is_mock", "0"),
])
def test_saved_results_reject_invalid_score_and_boolean_spellings(rows, field, value):
    result = analyze_dialogue_rows(rows, RecordingPredictor())
    result[0][field] = value
    with pytest.raises(PredictionError):
        read_dialogue_results_csv(io.BytesIO(csv_bytes(result)))


def test_statistics_count_conversations_once_and_keep_label_order(rows):
    result = analyze_dialogue_rows(rows, RecordingPredictor())
    for row, emotion, flag in zip(result, ("기쁨", "슬픔", "기쁨"), (True, False, None)):
        row.update(emotion=emotion, needs_review=flag)
    labels = ["슬픔", "기쁨", "분노"]
    assert summarize_dialogue_results(result, labels=labels) == {
        "total": 3,
        "emotions": [
            {"emotion": "슬픔", "count": 1, "ratio": 1 / 3},
            {"emotion": "기쁨", "count": 2, "ratio": 2 / 3},
            {"emotion": "분노", "count": 0, "ratio": 0.0},
        ],
        "review": {"required": 1, "not_required": 1, "unknown": 1},
    }
    assert summarize_dialogue_results([], labels=["기쁨"]) == {
        "total": 0, "emotions": [{"emotion": "기쁨", "count": 0, "ratio": 0.0}],
        "review": {"required": 0, "not_required": 0, "unknown": 0},
    }
