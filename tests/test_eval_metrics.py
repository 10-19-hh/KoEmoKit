"""Synthetic fixtures only: hand-checked metrics, fixed label order, file contract."""
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

import pytest

from koemokit.eval_metrics import (
    EvaluationMetricError, classification_metrics, confusion_matrix, error_analysis,
    evaluation_report, load_prediction_file, render_markdown,
)

ROOT = Path(__file__).resolve().parents[1]
LABELS = ("분노", "기쁨", "불안", "당황", "슬픔", "무기력")
MARKER = "PRIVATE_RECORD_DO_NOT_PRINT"


def close(a, b):
    return math.isclose(a, b, rel_tol=0, abs_tol=1e-12)


def test_perfect_predictions():
    result = classification_metrics(LABELS, LABELS)
    assert result["accuracy"] == 1.0 and result["macro_f1"] == 1.0
    assert result["confusion_matrix"]["matrix"] == [[int(i == j) for j in range(6)] for i in range(6)]
    assert result["undefined_metrics"] == []


def test_hand_computed_example():
    # 분노: gold 3 (2 hit, 1 -> 기쁨); 기쁨: gold 2 (1 hit, 1 -> 분노);
    # 불안: gold 1 (hit). 당황/슬픔/무기력: gold 0, predicted 0.
    gold = ["분노", "분노", "분노", "기쁨", "기쁨", "불안"]
    pred = ["분노", "분노", "기쁨", "기쁨", "분노", "불안"]
    result = classification_metrics(gold, pred)
    assert result["total"] == 6 and result["correct"] == 4 and close(result["accuracy"], 4 / 6)
    anger, joy, anxiety = (result["per_label"][x] for x in ("분노", "기쁨", "불안"))
    assert close(anger["precision"], 2 / 3) and close(anger["recall"], 2 / 3) and close(anger["f1"], 2 / 3)
    assert close(joy["precision"], 1 / 2) and close(joy["recall"], 1 / 2) and close(joy["f1"], 1 / 2)
    assert anxiety["precision"] == anxiety["recall"] == anxiety["f1"] == 1.0
    # Macro averages over all six labels; three absent labels count as 0.
    assert close(result["macro_f1"], (2 / 3 + 1 / 2 + 1) / 6)
    assert result["confusion_matrix"]["matrix"][0][:2] == [2, 1]
    assert result["confusion_matrix"]["matrix"][1][:2] == [1, 1]


def test_label_never_predicted_is_zero_and_reported():
    gold = ["분노", "기쁨", "무기력", "무기력"]
    pred = ["분노", "기쁨", "슬픔", "슬픔"]
    result = classification_metrics(gold, pred)
    lethargy, sadness = result["per_label"]["무기력"], result["per_label"]["슬픔"]
    assert lethargy == {"precision": 0.0, "recall": 0.0, "f1": 0.0, "support": 2,
                        "predicted": 0, "true_positive": 0}
    assert sadness["precision"] == 0.0 and sadness["support"] == 0 and sadness["predicted"] == 2
    assert {"label": "무기력", "metric": "precision"} in result["undefined_metrics"]
    assert {"label": "슬픔", "metric": "recall"} in result["undefined_metrics"]
    # 불안 never appears anywhere: all three ratios are undefined.
    assert {u["metric"] for u in result["undefined_metrics"] if u["label"] == "불안"} == {"precision", "recall", "f1"}


def test_matrix_uses_fixed_order_regardless_of_input_order():
    matrix = confusion_matrix(["무기력", "분노"], ["분노", "무기력"])
    assert matrix[0][5] == 1 and matrix[5][0] == 1 and sum(map(sum, matrix)) == 2


@pytest.mark.parametrize("labels", [
    ("기쁨", "분노", "불안", "당황", "슬픔", "무기력"),
    ("분노", "기쁨", "불안", "당황", "슬픔", "상처"),
    ("분노", "기쁨", "불안", "당황", "슬픔"),
    "분노기쁨",
])
def test_label_order_is_fixed(labels):
    with pytest.raises(EvaluationMetricError):
        classification_metrics(["분노"], ["분노"], labels)


@pytest.mark.parametrize("labels", [42, True, None, dict.fromkeys(LABELS), b"labels", [list(LABELS)]])
def test_label_order_invalid_types_raise_contract_error(labels):
    with pytest.raises(EvaluationMetricError):
        classification_metrics(["분노"], ["분노"], labels)


@pytest.mark.parametrize("gold,pred", [
    (["상처"], ["분노"]), ([""], ["분노"]), ([None], ["분노"]),
    (["분노"], ["중립"]), (["분노", "기쁨"], ["분노"]), ([], []), ("분노", "분노"),
])
def test_invalid_inputs_rejected(gold, pred):
    with pytest.raises(EvaluationMetricError):
        classification_metrics(gold, pred)


def test_invalid_input_errors_do_not_echo_values():
    with pytest.raises(EvaluationMetricError) as exc:
        classification_metrics([MARKER], ["분노"])
    assert MARKER not in str(exc.value)


def test_error_analysis_pairs_and_confidence_bins():
    gold = ["분노", "분노", "분노", "기쁨", "슬픔", "슬픔"]
    pred = ["기쁨", "기쁨", "분노", "기쁨", "무기력", "슬픔"]
    conf = [0.95, 0.6, 0.7, 1.0, 0.3, 0.85]
    result = error_analysis(gold, pred, conf)
    assert result["errors"] == 3 and close(result["error_rate"], 0.5)
    first, second = result["confused_pairs"]
    assert (first["gold"], first["predicted"], first["count"]) == ("분노", "기쁨", 2)
    assert close(first["share_of_gold_label"], 2 / 3) and close(first["share_of_errors"], 2 / 3)
    assert (second["gold"], second["predicted"], second["count"]) == ("슬픔", "무기력", 1)
    assert result["per_gold_label"]["분노"]["most_common_wrong_prediction"] == "기쁨"
    assert result["per_gold_label"]["기쁨"]["most_common_wrong_prediction"] is None
    assert result["per_gold_label"]["불안"]["error_rate"] is None
    bins = {tuple(b["range"]): (b["count"], b["correct"]) for b in result["confidence"]["bins"]}
    assert bins[(0.0, 0.5)] == (1, 0) and bins[(0.5, 0.65)] == (1, 0) and bins[(0.65, 0.8)] == (1, 1)
    assert bins[(0.8, 0.9)] == (1, 1) and bins[(0.9, 1.0)] == (2, 1)
    assert result["confidence"]["high_confidence_errors"] == 1
    assert result["confidence"]["incorrect"]["count"] == 3


@pytest.mark.parametrize("conf", [[0.5], [1.5, 0.5], [float("nan"), 0.5], [True, 0.5], ["0.5", 0.5]])
def test_invalid_confidence_rejected(conf):
    with pytest.raises(EvaluationMetricError):
        error_analysis(["분노", "기쁨"], ["분노", "기쁨"], conf)


def payload(rows=None, **overrides):
    rows = rows if rows is not None else [
        (gold, pred, score) for gold, pred, score in (
            ("분노", "분노", 0.9), ("기쁨", "기쁨", 0.8), ("불안", "당황", 0.4),
            ("당황", "당황", 0.7), ("슬픔", "무기력", 0.95), ("무기력", "무기력", 0.6))]
    data = {
        "schema_version": "fixture", "purpose": "historical_replay", "dataset_id": "fixture-v1",
        "source_sha256": {}, "created_at": "2026-01-01T00:00:00+09:00", "model": {}, "binding": {},
        "label_order": list(LABELS), "rows": len(rows), "candidate_gate": None,
        "independence_verified": False, "metrics_computed": False, "formal_performance_claim": False,
        "scope_note": "fixture",
        "predictions": [{"prepared_row_number": 100 + i, "label_true": g, "label_true_id": LABELS.index(g),
                         "label_pred": p, "label_pred_id": LABELS.index(p), "confidence": s,
                         "model_id": "fixture", "is_mock": False, "label_set_version": "remind-coarse-v2"}
                        for i, (g, p, s) in enumerate(rows)],
    }
    data.update(overrides)
    return data


def write(path, data):
    raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
    path.write_bytes(raw)
    return path, hashlib.sha256(raw).hexdigest()


def test_load_and_report_keep_scope_and_no_row_data(tmp_path):
    path, digest = write(tmp_path / "predictions.json", payload())
    before = path.read_bytes()
    loaded = load_prediction_file(path, expected_sha256=digest)
    assert loaded.rows == 6 and loaded.purpose == "historical_replay"
    report = evaluation_report(loaded)
    assert report["purpose"] == "historical_replay" and "새 독립 시험 성능이 아닙니다" in report["scope_note"]
    assert report["formal_performance_claim"] is False and report["independence_verified"] is False
    assert close(report["metrics"]["accuracy"], 4 / 6)
    text = json.dumps(report, ensure_ascii=False)
    assert "prepared_row_number" not in text and "model_id" not in text
    assert "historical_replay" in render_markdown(report)
    assert path.read_bytes() == before


@pytest.mark.parametrize("change", [
    "purpose", "rows", "label_order", "mock", "id_mismatch", "bool_id", "confidence_nan",
    "confidence_range", "excluded_label", "empty_gold", "version", "scope_flag", "missing_field",
])
def test_contract_violations_rejected(tmp_path, change):
    data = payload()
    row = data["predictions"][0]
    if change == "purpose": data["purpose"] = "training"
    if change == "rows": data["rows"] = 7
    if change == "label_order": data["label_order"] = list(reversed(LABELS))
    if change == "mock": row["is_mock"] = True
    if change == "id_mismatch": row["label_true_id"] = 3
    if change == "bool_id": row["label_true_id"] = False
    if change == "confidence_nan": row["confidence"] = float("nan")
    if change == "confidence_range": row["confidence"] = 1.2
    if change == "excluded_label": row["label_true"] = "상처"
    if change == "empty_gold": row["label_true"] = ""
    if change == "version": row["label_set_version"] = "other"
    if change == "scope_flag": data["formal_performance_claim"] = "false"
    if change == "missing_field": del row["confidence"]
    path, digest = write(tmp_path / "predictions.json", data)
    with pytest.raises(EvaluationMetricError):
        load_prediction_file(path, expected_sha256=digest)


def test_sha_mismatch_rejected_before_parsing(tmp_path):
    path, digest = write(tmp_path / "predictions.json", payload())
    with pytest.raises(EvaluationMetricError):
        load_prediction_file(path, expected_sha256="0" * 64)
    with pytest.raises(EvaluationMetricError):
        load_prediction_file(path, expected_sha256=digest.upper())


def test_row_errors_do_not_echo_values(tmp_path):
    data = payload()
    data["predictions"][0]["label_true"] = MARKER
    path, digest = write(tmp_path / "predictions.json", data)
    with pytest.raises(EvaluationMetricError) as exc:
        load_prediction_file(path, expected_sha256=digest)
    assert MARKER not in str(exc.value) and str(path) not in str(exc.value)


@pytest.mark.parametrize("dataset_id", ["fixture-v1", "Dataset_1.2-3", "a", "a" * 64, None])
def test_dataset_id_valid_or_null_is_preserved(tmp_path, dataset_id):
    path, digest = write(tmp_path / "predictions.json", payload(dataset_id=dataset_id))
    report = evaluation_report(load_prediction_file(path, expected_sha256=digest))
    assert report["dataset_id"] == dataset_id


def test_missing_dataset_id_remains_null(tmp_path):
    data = payload()
    del data["dataset_id"]
    path, digest = write(tmp_path / "predictions.json", data)
    assert evaluation_report(load_prediction_file(path, expected_sha256=digest))["dataset_id"] is None


def test_direct_report_rejects_unsafe_dataset_id(tmp_path):
    path, digest = write(tmp_path / "predictions.json", payload())
    loaded = load_prediction_file(path, expected_sha256=digest)
    with pytest.raises(EvaluationMetricError) as exc:
        evaluation_report(replace(loaded, dataset_id=f"C:/private/{MARKER}.json"))
    assert MARKER not in str(exc.value)


def run_cli(*args):
    return subprocess.run([sys.executable, "-X", "utf8", str(ROOT / "examples/evaluate_predictions.py"), *map(str, args)],
                          capture_output=True, text=True, encoding="utf-8", timeout=60)


@pytest.mark.parametrize("field,value", [
    ("dataset_id", f"C:/private/{MARKER}.json"),
    ("dataset_id", f"C:\\private\\{MARKER}.json"),
    ("dataset_id", f"https://example.invalid/?token={MARKER}"),
    ("dataset_id", ""), ("dataset_id", " leading-space"), ("dataset_id", "trailing-space "),
    ("dataset_id", "two words"), ("dataset_id", "line\nbreak"), ("dataset_id", "한글"),
    ("dataset_id", "a" * 65), ("dataset_id", "-leading"),
    ("dataset_id", 42), ("dataset_id", True), ("dataset_id", []), ("dataset_id", {}),
    ("label_order", 42), ("label_order", True), ("label_order", None),
    ("label_order", dict.fromkeys(LABELS)), ("label_order", MARKER),
    ("label_order", [list(LABELS)]),
])
def test_metadata_rejected_safely_before_cli_output(tmp_path, field, value):
    path, digest = write(tmp_path / "predictions.json", payload(**{field: value}))
    before = path.read_bytes()
    with pytest.raises(EvaluationMetricError) as exc:
        load_prediction_file(path, expected_sha256=digest)
    assert MARKER not in str(exc.value) and str(path) not in str(exc.value)

    out, md = tmp_path / "metrics.json", tmp_path / "metrics.md"
    done = run_cli("--predictions", path, "--expected-sha256", digest, "--output", out, "--markdown", md)
    assert done.returncode == 2
    assert "오류:" in done.stderr
    assert not done.stdout and not out.exists() and not md.exists()
    for private in (MARKER, str(path), str(ROOT), "Traceback"):
        assert private not in done.stderr
    assert path.read_bytes() == before


def test_cli_writes_new_reports_and_never_overwrites(tmp_path):
    path, digest = write(tmp_path / "predictions.json", payload())
    source = path.read_bytes()
    out, md = tmp_path / "metrics.json", tmp_path / "metrics.md"
    done = run_cli("--predictions", path, "--expected-sha256", digest, "--output", out, "--markdown", md)
    assert done.returncode == 0, done.stderr
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["rows"] == 6 and report["purpose"] == "historical_replay"
    assert "Confusion Matrix" in md.read_text(encoding="utf-8")
    first = out.read_bytes()
    again = run_cli("--predictions", path, "--expected-sha256", digest, "--output", out)
    assert again.returncode == 2 and out.read_bytes() == first
    assert path.read_bytes() == source


def test_cli_failure_creates_nothing(tmp_path):
    path, _ = write(tmp_path / "predictions.json", payload())
    out = tmp_path / "metrics.json"
    done = run_cli("--predictions", path, "--expected-sha256", "0" * 64, "--output", out)
    assert done.returncode == 2 and not out.exists()
    missing_parent = run_cli("--predictions", path, "--expected-sha256", "0" * 64,
                             "--output", tmp_path / "missing" / "m.json")
    assert missing_parent.returncode == 2


BLIND_SCRIPT = ROOT / "examples/make_blind_labeling_sheet.py"


def run_blind(*args):
    return subprocess.run([sys.executable, "-X", "utf8", str(BLIND_SCRIPT), *map(str, args)],
                          capture_output=True, text=True, encoding="utf-8", timeout=60)


def read_csv(path):
    import csv
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        return reader.fieldnames, list(reader)


def test_blind_sheet_uses_new_ids_and_separate_key(tmp_path):
    source = ROOT / "data/examples/eval_dialogues.csv"
    before = source.read_bytes()
    sheet_path, key_path = tmp_path / "blind.csv", tmp_path / "key.csv"
    done = run_blind("--input", source, "--output", sheet_path, "--key", key_path)
    assert done.returncode == 0, done.stderr
    assert source.read_bytes() == before  # source preserved
    _, original = read_csv(source)
    sheet_cols, sheet = read_csv(sheet_path)
    key_cols, key = read_csv(key_path)

    # the sheet: no answers, no original IDs, unique new IDs
    assert sheet_cols == ["blind_id", "hs01", "hs02", "hs03", "label"]
    assert all(row["label"] == "" for row in sheet)
    blind_ids = [row["blind_id"] for row in sheet]
    assert len(set(blind_ids)) == len(blind_ids) == len(original)
    original_ids = {row["id"] for row in original}
    assert not original_ids & set(blind_ids)
    assert "source_id" not in sheet_path.read_text(encoding="utf-8-sig")

    # the key: one-to-one between new and original IDs
    assert key_cols == ["blind_id", "source_id"]
    assert sorted(row["blind_id"] for row in key) == sorted(blind_ids)
    assert sorted(row["source_id"] for row in key) == sorted(original_ids)
    mapping = {row["blind_id"]: row["source_id"] for row in key}
    by_id = {row["id"]: row for row in original}
    for row in sheet:  # each sheet row is the original row its key entry names
        source_row = by_id[mapping[row["blind_id"]]]
        assert [row[c] for c in ("hs01", "hs02", "hs03")] == [source_row[c] for c in ("hs01", "hs02", "hs03")]

    # sorting by the new ID must not restore the grouped source order
    restored = [mapping[b] for b in sorted(blind_ids)]
    assert restored != [row["id"] for row in original]


def test_blind_sheet_order_is_not_reproducible(tmp_path):
    source = ROOT / "data/examples/eval_dialogues.csv"
    orders = []
    for n in range(2):
        key_path = tmp_path / f"key{n}.csv"
        assert run_blind("--input", source, "--output", tmp_path / f"s{n}.csv", "--key", key_path).returncode == 0
        orders.append([row["source_id"] for row in read_csv(key_path)[1]])
    assert orders[0] != orders[1]  # OS randomness, no public seed


def test_blind_sheet_refuses_overwrite_and_shared_paths(tmp_path):
    source = ROOT / "data/examples/eval_dialogues.csv"
    before = source.read_bytes()
    sheet_path, key_path = tmp_path / "blind.csv", tmp_path / "key.csv"
    assert run_blind("--input", source, "--output", sheet_path, "--key", key_path).returncode == 0
    saved = (sheet_path.read_bytes(), key_path.read_bytes())
    assert run_blind("--input", source, "--output", sheet_path, "--key", tmp_path / "k2.csv").returncode == 2
    assert run_blind("--input", source, "--output", tmp_path / "s2.csv", "--key", key_path).returncode == 2
    assert not (tmp_path / "k2.csv").exists() and not (tmp_path / "s2.csv").exists()
    assert (sheet_path.read_bytes(), key_path.read_bytes()) == saved
    same = tmp_path / "same.csv"
    assert run_blind("--input", source, "--output", same, "--key", same).returncode == 2
    assert not same.exists()
    assert run_blind("--input", source, "--output", source, "--key", tmp_path / "k3.csv").returncode == 2
    assert source.read_bytes() == before


def test_blind_rows_rejects_duplicate_or_missing_ids():
    sys.path.insert(0, str(ROOT / "examples"))
    try:
        from make_blind_labeling_sheet import blind_rows
    finally:
        sys.path.pop(0)
    header = "id,hs01,hs02,hs03\n"
    with pytest.raises(ValueError):
        blind_rows(header + "1,a,b,c\n1,d,e,f\n")
    with pytest.raises(ValueError):
        blind_rows(header + ",a,b,c\n")
    with pytest.raises(ValueError):
        blind_rows("id,hs01\n1,a\n")
    sheet, key = blind_rows(header + "x1,a,b,c\nx2,d,e,f\n")
    assert {row["blind_id"] for row in sheet} == {row["blind_id"] for row in key}
