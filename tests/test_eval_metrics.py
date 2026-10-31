"""Synthetic fixtures only: hand-checked metrics, fixed label order, file contract."""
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


def run_cli(*args):
    return subprocess.run([sys.executable, "-X", "utf8", str(ROOT / "examples/evaluate_predictions.py"), *map(str, args)],
                          capture_output=True, text=True, encoding="utf-8", timeout=60)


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


def test_blind_sheet_hides_answers_and_shuffles(tmp_path):
    import csv
    source = ROOT / "data/examples/eval_dialogues.csv"
    out = tmp_path / "blind.csv"
    done = subprocess.run([sys.executable, "-X", "utf8", str(ROOT / "examples/make_blind_labeling_sheet.py"),
                           "--input", str(source), "--output", str(out)],
                          capture_output=True, text=True, encoding="utf-8", timeout=60)
    assert done.returncode == 0, done.stderr
    with source.open(encoding="utf-8-sig", newline="") as stream:
        original = list(csv.DictReader(stream))
    with out.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        blind = list(reader)
    assert reader.fieldnames == ["id", "hs01", "hs02", "hs03", "label"]
    assert all(row["label"] == "" for row in blind)
    assert sorted(r["id"] for r in blind) == sorted(r["id"] for r in original)
    assert [r["id"] for r in blind] != [r["id"] for r in original]
    by_id = {r["id"]: r for r in original}
    assert all(r["hs01"] == by_id[r["id"]]["hs01"] for r in blind)
    again = subprocess.run([sys.executable, "-X", "utf8", str(ROOT / "examples/make_blind_labeling_sheet.py"),
                            "--input", str(source), "--output", str(out)], capture_output=True, timeout=60)
    assert again.returncode == 2
