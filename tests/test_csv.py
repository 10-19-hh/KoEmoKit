"""CSV파트 regression tests; no internet/model weights required."""
import copy
import io
import json
import os
import sys
import types
from pathlib import Path

import pytest

from koemokit.batch import (
    PredictionError, analyze_rows, emotion_statistics, normalize_prediction,
    read_results_csv, results_json_bytes, summarize_results, validate_results,
)
from koemokit.csv_cli import main
from koemokit.csv_io import (
    CSVValidationError, csv_bytes, read_csv, validate_input, write_bytes, write_csv,
)
from koemokit.predictors import MockPredictor
from koemokit.schema import LABEL_SET_VERSION, Prediction


@pytest.fixture
def rows():
    return [{"id": "001", "text": "안녕, 친구", "note": "NA"},
            {"id": "002", "text": '첫째 줄\n"둘째 줄"', "note": "False"}]


class FixtureAnalyzer:
    """Contract-only fixture, NOT a trained emotion model."""
    def predict(self, text):
        return Prediction(text=text, label="기쁨", confidence=0.8)

    def predict_batch(self, texts):
        return [self.predict(text) for text in texts]


def test_roundtrip_with_bom_quotes_newline_and_strings(rows, tmp_path):
    path = tmp_path / "한글 공백.csv"
    write_csv(path, rows)
    assert path.read_bytes().startswith(b"\xef\xbb\xbf")
    assert read_csv(path) == rows
    assert rows[0]["id"] == "001"


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "cp949"])
def test_explicit_encodings(encoding):
    content = "id,text\n001,반가워요\n".encode(encoding)
    assert read_csv(io.BytesIO(content), encoding=encoding)[0]["id"] == "001"


@pytest.mark.parametrize("content", [
    "", "id,text\n", "id,other\n1,x", "text\nx", "id,text,text\n1,x,y",
    "id, text\n1,x", "id,\n1,x", "id,text\n1", "id,text\n1,x,y",
    "id,text\n1,", "id,text\n1,   ", "id,text\n,x", "id,text\n 1,x",
    "id,text\n1,x\n1,y", 'id,text\n1,"unclosed', "id,text\n1,\x00",
    "id,text\n,", "id,text\n   ",
])
def test_invalid_csv_is_rejected(content):
    with pytest.raises(CSVValidationError):
        read_csv(io.StringIO(content))


def test_blank_physical_lines_are_not_blank_records():
    assert read_csv(io.StringIO("id,text\n\n001,안녕\n\n")) == [{"id": "001", "text": "안녕"}]


def test_team_example_is_readable():
    path = Path(__file__).resolve().parents[1] / "data/examples/sample_sentences.csv"
    assert len(read_csv(path)) == 3


def test_upload_restores_cursor_and_can_be_read_twice(rows):
    upload = io.BytesIO(csv_bytes(rows))
    upload.seek(8)
    assert read_csv(upload) == read_csv(upload) == rows
    assert upload.tell() == 8
    assert not upload.closed


def test_upload_restores_cursor_on_validation_error():
    upload = io.BytesIO(b"id,text\n1,\n")
    upload.seek(3)
    with pytest.raises(CSVValidationError):
        read_csv(upload)
    assert upload.tell() == 3


def test_nonseekable_stream():
    class Stream:
        def read(self, size):
            return b"id,text\n1,hello\n"
    assert read_csv(Stream())[0]["text"] == "hello"


def test_wrong_encoding():
    with pytest.raises(CSVValidationError):
        read_csv(io.BytesIO("id,text\n1,안녕".encode("cp949")))


@pytest.mark.parametrize("options", [{"max_bytes": 3}, {"max_rows": 1}])
def test_size_limits(options):
    with pytest.raises(CSVValidationError):
        read_csv(io.StringIO("id,text\n1,one\n2,two"), **options)


@pytest.mark.parametrize("options", [{"max_bytes": 0}, {"max_rows": True}, {"max_rows": -1}])
def test_bad_limits(options):
    with pytest.raises(ValueError):
        read_csv(io.StringIO("id,text\n1,x"), **options)


def test_duplicate_policy_is_explicit():
    data = [{"id": "1", "text": "x"}, {"id": "1", "text": "y"}]
    validate_input(data, require_unique_ids=False)
    with pytest.raises(CSVValidationError):
        validate_input(data)


@pytest.mark.parametrize("bad", [[], [{"id": 1, "text": "x"}], [{"id": "1", "text": None}],
                                     [{"id": "1", "text": "x"}, {"id": "2", "text": "y", "extra": "z"}]])
def test_bad_in_memory_input(bad):
    with pytest.raises(CSVValidationError):
        validate_input(bad)


def test_csv_serializer_does_not_drop_extra_keys(rows):
    bad = copy.deepcopy(rows)
    bad[1]["extra"] = "not in header"
    with pytest.raises(CSVValidationError):
        csv_bytes(bad)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), {"nested": 1}, [1], "a\x00b"])
def test_bad_export_cells(bad):
    with pytest.raises(CSVValidationError):
        csv_bytes([{"x": bad}])


def test_formula_escaping_is_opt_in():
    data = [{"id": "001", "text": "=1+1"}]
    assert read_csv(io.BytesIO(csv_bytes(data))) == data
    assert read_csv(io.BytesIO(csv_bytes(data, excel_safe=True)))[0]["text"] == "'=1+1"
    assert data[0]["text"] == "=1+1"


def test_file_overwrite_requires_opt_in_and_cleans_temp(tmp_path, rows):
    path = tmp_path / "result.csv"
    write_csv(path, rows)
    before = path.read_bytes()
    with pytest.raises(FileExistsError):
        write_csv(path, [{"id": "3", "text": "changed"}])
    assert path.read_bytes() == before
    assert sorted(p.name for p in tmp_path.iterdir()) == ["result.csv"]
    write_csv(path, [{"id": "3", "text": "changed"}], overwrite=True)
    assert read_csv(path)[0]["id"] == "3"


def test_failed_publish_cleans_temporary_file(monkeypatch, tmp_path):
    def fail(*args):
        raise OSError("simulated filesystem failure")
    monkeypatch.setattr(os, "link", fail)
    with pytest.raises(OSError):
        write_bytes(tmp_path / "result.csv", b"data")
    assert list(tmp_path.iterdir()) == []


def test_serialization_error_cannot_damage_existing_file(tmp_path):
    path = tmp_path / "result.csv"
    path.write_bytes(b"original")
    with pytest.raises(CSVValidationError):
        write_csv(path, [{"bad": float("nan")}], overwrite=True)
    assert path.read_bytes() == b"original"


@pytest.mark.parametrize("raw", [Prediction("hello", "기쁨", 0.8),
    {"label": "기쁨", "confidence": 0.8}, {"emotion": "기쁨", "confidence": 0.8}])
def test_existing_and_planned_prediction_interfaces(raw):
    metadata = {"model_id": "unspecified", "is_mock": False,
                "label_set_version": LABEL_SET_VERSION} if isinstance(raw, Prediction) else {
                    "model_id": None, "is_mock": None, "label_set_version": None}
    assert normalize_prediction(raw, text="hello") == {
        "emotion": "기쁨", "confidence": 0.8, "needs_review": None, **metadata}


def test_missing_score_and_review_are_unknown():
    result = normalize_prediction(Prediction("x", "상처"), text="x", review_threshold=0.9)
    assert result == {"emotion": "상처", "confidence": None, "needs_review": None,
                      "model_id": "unspecified", "is_mock": False,
                      "label_set_version": LABEL_SET_VERSION}


@pytest.mark.parametrize("value", [True, "0.8", -0.1, 1.1, float("nan"), float("inf"), 10**500])
def test_invalid_score(value):
    with pytest.raises(PredictionError):
        normalize_prediction({"label": "기쁨", "confidence": value}, text="x")


@pytest.mark.parametrize("value", ["False", "true", 0, 1, []])
def test_review_never_uses_truthiness(value):
    with pytest.raises(PredictionError):
        normalize_prediction({"label": "기쁨", "needs_review": value}, text="x")


@pytest.mark.parametrize("raw", [{"label": ""}, {"label": " 기쁨"}, {"label": 1},
    {"label": "기쁨", "emotion": "불안"}, {"label": "기쁨", "text": "other"}, "기쁨"])
def test_bad_prediction_output(raw):
    with pytest.raises(PredictionError):
        normalize_prediction(raw, text="x")


def test_threshold_boundary_and_explicit_flag_precedence():
    raw = {"label": "기쁨", "confidence": 0.8}
    assert normalize_prediction(raw, text="x", review_threshold=0.8)["needs_review"] is False
    assert normalize_prediction(raw, text="x", review_threshold=0.81)["needs_review"] is True
    assert normalize_prediction({**raw, "needs_review": False}, text="x", review_threshold=0.99)["needs_review"] is False


def test_label_set_is_not_hardcoded():
    assert normalize_prediction({"label": "새라벨"}, text="x")["emotion"] == "새라벨"
    with pytest.raises(PredictionError):
        normalize_prediction({"label": "새라벨"}, text="x", labels=["기쁨", "슬픔"])


@pytest.mark.parametrize("labels", ["기쁨", [], ["기쁨", "기쁨"], [""], [1]])
def test_invalid_label_configuration(labels):
    with pytest.raises(ValueError):
        emotion_statistics([], labels=labels)


def test_batch_matches_single_and_preserves_input(rows):
    before = copy.deepcopy(rows)
    single = analyze_rows(rows, FixtureAnalyzer())
    batched = analyze_rows(rows, FixtureAnalyzer(), use_batch=True, batch_size=1)
    assert single == batched
    assert rows == before
    assert [row["id"] for row in single] == ["001", "002"]
    assert single[0]["note"] == "NA"
    assert summarize_results(single)["review"] == {"required": 0, "not_required": 0, "unknown": 2}


@pytest.mark.parametrize("output", [[], [Prediction("x", "기쁨")], "wrong", {}])
def test_batch_shape_is_checked(rows, output):
    class Model:
        def predict_batch(self, texts):
            return output
    with pytest.raises(PredictionError):
        analyze_rows(rows, Model(), use_batch=True)


def test_batch_order_is_checked_when_text_is_present(rows):
    class Model:
        def predict_batch(self, texts):
            return [Prediction(text, "기쁨") for text in reversed(texts)]
    with pytest.raises(PredictionError):
        analyze_rows(rows, Model(), use_batch=True)


@pytest.mark.parametrize("column", ["emotion", "confidence", "needs_review",
                                    "model_id", "is_mock", "label_set_version"])
def test_reserved_columns_are_not_overwritten(rows, column):
    data = [{**row, column: "기존값"} for row in rows]
    with pytest.raises(CSVValidationError):
        analyze_rows(data, FixtureAnalyzer())


def test_ground_truth_label_column_is_preserved(rows):
    data = [{**row, "label": "슬픔"} for row in rows]
    results = analyze_rows(data, FixtureAnalyzer())
    assert validate_results(results)[0]["label"] == "슬픔"
    assert results[0]["emotion"] == "기쁨"


def test_model_exception_is_not_silently_skipped(rows):
    class Broken:
        def predict(self, text):
            raise RuntimeError("fixture error")
    with pytest.raises(PredictionError):
        analyze_rows(rows, Broken())


def test_unavailable_method_and_invalid_batch_size(rows):
    with pytest.raises(TypeError):
        analyze_rows(rows, object())
    with pytest.raises(ValueError):
        analyze_rows(rows, FixtureAnalyzer(), batch_size=True)


def test_results_roundtrip_and_json_null(rows):
    results = analyze_rows(rows, FixtureAnalyzer())
    results[0]["confidence"] = None
    results[1]["needs_review"] = False
    restored = read_results_csv(io.BytesIO(csv_bytes(results)))
    assert restored == results
    assert json.loads(results_json_bytes(results))["results"] == results


def test_team_mock_metadata_survives_csv_json_and_summary(rows):
    results = analyze_rows(rows, MockPredictor())
    before = copy.deepcopy(results)
    restored = read_results_csv(io.BytesIO(csv_bytes(results)))
    document = json.loads(results_json_bytes(restored))
    assert restored == results == before
    assert document["results"] == results
    assert document["summary"] == summarize_results(results)
    assert document["summary"]["review"]["unknown"] == len(rows)
    for row in restored:
        assert row["model_id"] == "mock-v1"
        assert row["is_mock"] is True
        assert row["label_set_version"] == "remind-coarse-v2"
        assert row["confidence"] is None
        assert row["needs_review"] is None


def test_mapping_metadata_preserves_explicit_values_and_missing_is_unknown():
    raw = {"label": "기쁨", "model_id": "model-v2", "is_mock": False,
           "label_set_version": "custom-v2"}
    result = normalize_prediction(raw, text="x")
    assert {key: result[key] for key in ("model_id", "is_mock", "label_set_version")} == {
        "model_id": "model-v2", "is_mock": False, "label_set_version": "custom-v2"}
    unknown = normalize_prediction({"label": "기쁨"}, text="x")
    assert unknown["model_id"] is unknown["is_mock"] is unknown["label_set_version"] is None


@pytest.mark.parametrize("name,value", [
    ("model_id", ""), ("model_id", " model-v1"), ("model_id", "a\x00b"), ("model_id", 1),
    ("label_set_version", ""), ("label_set_version", "v1\n"), ("label_set_version", True),
    ("is_mock", "False"), ("is_mock", "true"), ("is_mock", 0), ("is_mock", 1),
])
def test_invalid_prediction_metadata_is_rejected(name, value):
    with pytest.raises(PredictionError):
        normalize_prediction({"label": "기쁨", name: value}, text="x")


@pytest.mark.parametrize("flag", [True, False, None])
def test_saved_mock_flag_roundtrip_preserves_three_states(flag):
    raw = {"label": "기쁨", "model_id": None, "is_mock": flag, "label_set_version": None}
    result = {"id": "001", "text": "x", **normalize_prediction(raw, text="x")}
    assert read_results_csv(io.BytesIO(csv_bytes([result]))) == [result]


def test_legacy_result_csv_keeps_missing_metadata_unknown():
    text = "id,text,emotion,confidence,needs_review,note\n001,원문,기쁨,0.8,False,NA\n"
    rows = read_results_csv(io.StringIO(text))
    assert rows == [{"id": "001", "text": "원문", "emotion": "기쁨", "confidence": 0.8,
                     "needs_review": False, "note": "NA", "model_id": None,
                     "is_mock": None, "label_set_version": None}]
    assert json.loads(results_json_bytes(rows))["results"][0]["is_mock"] is None


@pytest.mark.parametrize("value", ["Falsee", "0", "none"])
def test_invalid_saved_mock_flag_is_rejected(value):
    text = f"id,text,emotion,confidence,needs_review,is_mock\n001,x,기쁨,0.8,,{value}\n"
    with pytest.raises(PredictionError):
        read_results_csv(io.StringIO(text))


def test_mixed_prediction_formats_produce_consistent_csv_columns(rows):
    class Mixed:
        def predict(self, text):
            if text == rows[0]["text"]:
                return MockPredictor().predict(text)
            return {"label": "기쁨"}
    results = analyze_rows(rows, Mixed())
    restored = read_results_csv(io.BytesIO(csv_bytes(results)))
    assert restored == results
    assert restored[0]["is_mock"] is True
    assert restored[1]["is_mock"] is None


@pytest.mark.parametrize("value", ["Falsee", "0", "none"])
def test_invalid_saved_review(value):
    text = f"id,text,emotion,confidence,needs_review\n001,x,기쁨,0.8,{value}\n"
    with pytest.raises(PredictionError):
        read_results_csv(io.StringIO(text))


def test_statistics_with_missing_categories_and_empty_input():
    data = [{"emotion": "기쁨"}] * 4 + [{"emotion": "슬픔"}] * 6
    stats = emotion_statistics(data, labels=["기쁨", "슬픔", "불안"])
    assert [s["count"] for s in stats] == [4, 6, 0]
    assert [s["ratio"] for s in stats] == [0.4, 0.6, 0.0]
    assert emotion_statistics([], labels=["기쁨"])[0]["ratio"] == 0
    assert summarize_results([])["total"] == 0


def test_review_summary_counts_unknown_separately():
    rows = [{"id": str(i), "text": "x", "emotion": "기쁨", "confidence": None, "needs_review": v}
            for i, v in enumerate([True, False, None])]
    assert summarize_results(rows)["review"] == {"required": 1, "not_required": 1, "unknown": 1}


@pytest.fixture
def factory_module(monkeypatch):
    module = types.ModuleType("csv_fixture_factory")
    module.create = lambda: FixtureAnalyzer()
    monkeypatch.setitem(sys.modules, module.__name__, module)
    return "csv_fixture_factory:create"


@pytest.mark.parametrize("suffix", ["csv", "json"])
def test_cli_end_to_end(tmp_path, rows, factory_module, suffix, capsys):
    source, target = tmp_path / "input.csv", tmp_path / f"result.{suffix}"
    write_csv(source, rows)
    assert main(["validate", str(source)]) == 0
    assert main(["analyze", str(source), "--factory", factory_module, "--output", str(target)]) == 0
    if suffix == "csv":
        assert len(read_results_csv(target)) == 2
        assert main(["summarize", str(target)]) == 0
    else:
        assert json.loads(target.read_text(encoding="utf-8"))["summary"]["total"] == 2
    assert main(["analyze", str(source), "--factory", factory_module, "--output", str(target)]) == 2
    assert "오류" in capsys.readouterr().err


def test_cli_refuses_input_overwrite_even_with_flag(tmp_path, rows, factory_module):
    path = tmp_path / "input.csv"
    write_csv(path, rows)
    before = path.read_bytes()
    assert main(["analyze", str(path), "--factory", factory_module,
                 "--output", str(path), "--overwrite"]) == 2
    assert path.read_bytes() == before


def test_cli_refuses_hardlink_alias(tmp_path, rows, factory_module):
    source, target = tmp_path / "in.csv", tmp_path / "alias.csv"
    write_csv(source, rows)
    os.link(source, target)
    assert main(["analyze", str(source), "--factory", factory_module,
                 "--output", str(target), "--overwrite"]) == 2


@pytest.mark.parametrize("factory", ["missing_separator", "does_not_exist:create", "csv_fixture_factory:absent"])
def test_cli_bad_factory_does_not_create_output(tmp_path, rows, factory_module, factory):
    source, target = tmp_path / "in.csv", tmp_path / "out.csv"
    write_csv(source, rows)
    assert main(["analyze", str(source), "--factory", factory, "--output", str(target)]) == 2
    assert not target.exists()


def test_cli_model_failure_leaves_no_output(tmp_path, rows, monkeypatch):
    module = types.ModuleType("broken_csv_factory")
    class Broken:
        def predict(self, text):
            raise RuntimeError("fixture error")
    module.create = Broken
    monkeypatch.setitem(sys.modules, module.__name__, module)
    source, target = tmp_path / "in.csv", tmp_path / "out.csv"
    write_csv(source, rows)
    assert main(["analyze", str(source), "--factory", "broken_csv_factory:create", "--output", str(target)]) == 2
    assert not target.exists()


def test_invalid_type_options(rows):
    with pytest.raises(ValueError):
        validate_input(rows, require_unique_ids="False")
    with pytest.raises(ValueError):
        analyze_rows(rows, FixtureAnalyzer(), use_batch="False")
    with pytest.raises(TypeError):
        summarize_results("")
    with pytest.raises(CSVValidationError):
        csv_bytes([{"x": 10**500}])


@pytest.mark.parametrize("threshold", [True, -0.01, 1.01, float("nan"), "0.5"])
def test_bad_threshold_precedes_model_call(rows, threshold):
    with pytest.raises(PredictionError):
        analyze_rows(rows, FixtureAnalyzer(), review_threshold=threshold)


def test_cli_batch_and_explicit_threshold(tmp_path, rows, factory_module):
    source, target = tmp_path / "in.csv", tmp_path / "out.csv"
    write_csv(source, rows)
    assert main(["analyze", str(source), "--factory", factory_module, "--output", str(target),
                 "--batch", "--batch-size", "1", "--review-threshold", "0.9"]) == 0
    assert all(row["needs_review"] is True for row in read_results_csv(target))
