"""CSV download verification: fixtures are not actual learned-model evidence."""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from koemokit import download_check as check
from koemokit.csv_io import CSVValidationError, csv_bytes
from koemokit.dialogue_batch import dialogue_results_json_bytes, read_dialogue_results_csv
from koemokit.schema import EMOTION_LABELS, LABEL_SET_VERSION
from koemokit.web_workflow import analyze_dialogue_upload, load_conversation_predictor

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def original():
    return [
        {"id": "001", "hs01": '안녕, "친구"\n새 줄', "hs02": "  준비를 끝냈어.  ",
         "hs03": "", "note": "NA", "text": "원본 부가 컬럼"},
        {"id": "002", "hs01": "내일 발표야.", "hs02": "실수할까 봐 걱정돼.",
         "hs03": "   ", "note": "False", "text": "001"},
        {"id": "003", "hs01": "내일 발표야.", "hs02": "실수할까 봐 걱정돼.",
         "hs03": "재차 확인했어.", "note": "001", "text": "NA"},
    ]


@pytest.fixture
def results(original):
    # is_mock=False exercises a file field, not real model execution.
    return [{**row, "emotion": label, "confidence": 0.8,
             "needs_review": flag, "model_id": "test-fixture-only",
             "is_mock": False, "label_set_version": LABEL_SET_VERSION}
            for row, label, flag in zip(original, ["기쁨", "기쁨", "불안"], [None, True, False])]


def write_artifact(path, rows, *, all_labels=False):
    if path.suffix == ".csv":
        path.write_bytes(csv_bytes(rows))
    else:
        path.write_bytes(dialogue_results_json_bytes(rows, labels=EMOTION_LABELS if all_labels else None))


@pytest.fixture
def files(tmp_path, original, results):
    paths = dict(zip(check.ARTIFACT_ROLES, [tmp_path / n for n in
                     ("input.csv", "cli.csv", "cli.json", "web.csv", "web.json")]))
    paths["input"].write_bytes(csv_bytes(original))
    for role in check.ARTIFACT_ROLES[1:]:
        write_artifact(paths[role], results, all_labels=role == "web_json")
    return paths


def verify(files, **kwargs):
    return check.verify_downloads(*(files[role] for role in check.ARTIFACT_ROLES), **kwargs)


def arguments(files, report, *, allow_mock=False):
    args = []
    for role, path in files.items():
        args += ["--" + role.replace("_", "-"), str(path)]
    args += ["--report", str(report)]
    return args + (["--allow-mock"] if allow_mock else [])


def test_valid_exports_keep_provenance_claims_separate(files):
    report = verify(files)
    assert report["status"] == "passed"
    assert report["rows"] == 3
    assert report["reported_model_type"] == "real"
    assert report["browser_actions_verified"] is False
    assert report["model_weights_verified"] is False
    assert report["performance_evaluation"] is False
    assert set(report["sha256"]) == set(check.ARTIFACT_ROLES)
    text = json.dumps(report, ensure_ascii=False)
    assert "친구" not in text and "test-fixture-only" not in text
    assert str(files["input"].parent) not in text


@pytest.fixture(scope="module")
def large_csv_files(tmp_path_factory):
    """Keep each cell valid while prediction columns cross the 20 MiB limit."""
    directory = tmp_path_factory.mktemp("large-downloads")
    paths = dict(zip(check.ARTIFACT_ROLES, [directory / name for name in
                     ("input.csv", "cli.csv", "cli.json", "web.csv", "web.json")]))
    original = [{"id": f"{index:05d}", "hs01": "a" * 1000, "hs02": "b" * 1000}
                for index in range(10_400)]
    results = [{**row, "emotion": "기쁨", "confidence": 0.8,
                "needs_review": False, "model_id": "test-fixture-only",
                "is_mock": False, "label_set_version": LABEL_SET_VERSION}
               for row in original]
    paths["input"].write_bytes(csv_bytes(original))
    for kind, payload in (("csv", csv_bytes(results)),
                          ("json", dialogue_results_json_bytes(results))):
        for prefix in ("cli", "web"):
            paths[f"{prefix}_{kind}"].write_bytes(payload)
    return paths


def test_results_above_20_mib_pass_all_csv_reads_and_write_report(large_csv_files):
    paths = large_csv_files
    default_limit = 20 * 1024 * 1024
    assert paths["input"].stat().st_size <= default_limit
    for role in ("cli_csv", "web_csv"):
        assert default_limit < paths[role].stat().st_size < check.MAX_FILE_BYTES
        # Ordinary callers retain the original default rather than a global increase.
        with pytest.raises(CSVValidationError, match="파일 크기"):
            read_dialogue_results_csv(paths[role])
    assert all(paths[role].stat().st_size <= check.MAX_FILE_BYTES
               for role in check.ARTIFACT_ROLES)
    report_path = paths["input"].parent / "report.json"
    assert check.main(arguments(paths, report_path)) == 0
    report = json.loads(report_path.read_bytes())
    assert report["status"] == "passed"
    assert report["rows"] == 10_400
    assert set(report["sha256"]) == set(check.ARTIFACT_ROLES)


@pytest.mark.parametrize("role", check.ARTIFACT_ROLES)
def test_file_above_64_mib_is_rejected_without_report(files, tmp_path, capsys, role):
    with files[role].open("r+b") as stream:
        stream.truncate(check.MAX_FILE_BYTES + 1)
    report = tmp_path / "oversized-report.json"
    assert check.main(arguments(files, report)) == 2
    captured = capsys.readouterr()
    assert "64 MiB" in captured.err
    assert "파일 대조 통과" not in captured.out
    assert not report.exists()


def test_original_above_20_mib_is_rejected_without_report(files, tmp_path, capsys):
    # Blank physical lines leave valid CSV data, but still count toward its limit.
    limit = 20 * 1024 * 1024
    with files["input"].open("ab") as stream:
        stream.write(b"\n" * (limit + 1 - files["input"].stat().st_size))
    assert limit < files["input"].stat().st_size < check.MAX_FILE_BYTES
    report = tmp_path / "oversized-input-report.json"
    assert check.main(arguments(files, report)) == 2
    captured = capsys.readouterr()
    assert "원본 입력" in captured.err
    assert "파일 대조 통과" not in captured.out
    assert not report.exists()


@pytest.mark.parametrize("role", check.ARTIFACT_ROLES[1:])
@pytest.mark.parametrize("field,value", [
    ("id", "999"), ("hs01", "수정된 원문"), ("note", "missing"),
    ("emotion", "슬픔"), ("confidence", 0.7), ("needs_review", False),
    ("model_id", "different-model"), ("label_set_version", "different-version"),
])
def test_changed_fields_are_rejected(files, results, role, field, value):
    changed = copy.deepcopy(results)
    changed[0][field] = value
    if field == "model_id":
        for row in changed:
            row[field] = value
    write_artifact(files[role], changed)
    with pytest.raises(check.DownloadMismatch):
        verify(files)


@pytest.mark.parametrize("role", check.ARTIFACT_ROLES[1:])
@pytest.mark.parametrize("kind", ["reorder", "drop_row", "drop_metadata", "extra_column"])
def test_shape_or_metadata_loss(files, results, role, kind):
    changed = copy.deepcopy(results)
    if kind == "reorder":
        changed.reverse()
    elif kind == "drop_row":
        changed.pop()
    elif kind == "drop_metadata":
        for row in changed:
            del row["model_id"]
    else:
        for row in changed:
            row["unexpected"] = "extra"
    # Write JSON directly to avoid serializer normalizing missing metadata.
    if files[role].suffix == ".json":
        document = json.loads(files[role].read_bytes())
        document["results"] = changed
        files[role].write_text(json.dumps(document), encoding="utf-8")
    else:
        files[role].write_bytes(csv_bytes(changed))
    with pytest.raises(check.DownloadMismatch):
        verify(files)


@pytest.mark.parametrize("change,passes", [(5e-7, True), (2e-6, False)])
def test_score_absolute_tolerance(files, results, change, passes):
    changed = copy.deepcopy(results)
    changed[0]["confidence"] += change
    write_artifact(files["web_csv"], changed)
    if passes:
        assert verify(files)["status"] == "passed"
    else:
        with pytest.raises(check.DownloadMismatch):
            verify(files)


@pytest.mark.parametrize("mutation", ["total", "boolean_total", "ratio", "count", "review",
                                     "missing_label", "duplicate_label", "unknown_label"])
def test_summary_recomputed_not_trusted(files, mutation):
    doc = json.loads(files["web_json"].read_bytes())
    summary = doc["summary"]
    if mutation == "total":
        summary["total"] = 4
    elif mutation == "boolean_total":
        summary["total"] = True
    elif mutation == "ratio":
        summary["emotions"][1]["ratio"] = 0.1
    elif mutation == "count":
        summary["emotions"][1]["count"] = True
    elif mutation == "review":
        summary["review"]["unknown"] = False
    elif mutation == "missing_label":
        summary["emotions"] = [e for e in summary["emotions"] if e["emotion"] != "기쁨"]
    elif mutation == "duplicate_label":
        summary["emotions"].append(summary["emotions"][0])
    else:
        summary["emotions"][0]["emotion"] = "상처"
    files["web_json"].write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(check.DownloadMismatch):
        verify(files)


@pytest.mark.parametrize("role", ["cli_json", "web_json"])
def test_duplicate_json_keys_rejected(files, role):
    data = files[role].read_text(encoding="utf-8")
    files[role].write_text(data.replace('"total": 3', '"total": 999, "total": 3'), encoding="utf-8")
    with pytest.raises(check.DownloadMismatch):
        verify(files)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), True, "0.8", -0.1, 1.1])
def test_invalid_json_scores(files, value):
    doc = json.loads(files["web_json"].read_bytes())
    doc["results"][0]["confidence"] = value
    files["web_json"].write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(check.DownloadMismatch):
        verify(files)


def test_mock_requires_explicit_permission(files, results):
    for row in results:
        row.update(is_mock=True, confidence=None, model_id="fixture-mock")
    for role in check.ARTIFACT_ROLES[1:]:
        write_artifact(files[role], results)
    with pytest.raises(check.DownloadMismatch):
        verify(files)
    assert verify(files, allow_mock=True)["reported_model_type"] == "mock"


def test_unknown_model_type_still_rejected_with_mock_option(files, results):
    for row in results:
        row["is_mock"] = None
    for role in check.ARTIFACT_ROLES[1:]:
        write_artifact(files[role], results)
    with pytest.raises(check.DownloadMismatch):
        verify(files, allow_mock=True)


def test_missing_score_cannot_pass_default_real_check(files, results):
    for row in results:
        row["confidence"] = None
    for role in check.ARTIFACT_ROLES[1:]:
        write_artifact(files[role], results)
    with pytest.raises(check.DownloadMismatch):
        verify(files)


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "cp949"])
def test_original_input_encoding(files, encoding):
    text = files["input"].read_text(encoding="utf-8-sig")
    files["input"].write_bytes(text.encode(encoding))
    assert verify(files, input_encoding=encoding)["rows"] == 3


def test_missing_optional_hs03_stays_missing(files, original, results):
    for row in original + results:
        del row["hs03"]
    files["input"].write_bytes(csv_bytes(original))
    for role in check.ARTIFACT_ROLES[1:]:
        write_artifact(files[role], results)
    assert verify(files)["rows"] == 3


def test_summary_order_and_zero_categories_are_not_false_mismatches(files):
    doc = json.loads(files["web_json"].read_bytes())
    doc["summary"]["emotions"].reverse()
    files["web_json"].write_text(json.dumps(doc), encoding="utf-8")
    assert verify(files)["status"] == "passed"


def test_same_file_and_hardlink_alias_rejected(files, tmp_path):
    with pytest.raises(check.DownloadMismatch):
        verify({**files, "web_csv": files["cli_csv"]})
    alias = tmp_path / "alias.csv"
    os.link(files["cli_csv"], alias)
    with pytest.raises(check.DownloadMismatch):
        verify({**files, "web_csv": alias})


def test_file_change_during_verification_prevents_report(files, monkeypatch):
    original_read = check._snapshot
    calls = 0
    def changed(path):
        nonlocal calls
        calls += 1
        data = original_read(path)
        return data + b"\n" if calls == 6 else data
    monkeypatch.setattr(check, "_snapshot", changed)
    with pytest.raises(check.DownloadMismatch, match="변경"):
        verify(files)


def test_cli_writes_report_once_and_preserves_it(files, tmp_path):
    report = tmp_path / "verification.json"
    args = arguments(files, report)
    assert check.main(args) == 0
    before = report.read_bytes()
    assert json.loads(before)["status"] == "passed"
    assert check.main(args) == 2
    assert report.read_bytes() == before


def test_failure_creates_no_success_report_or_private_error(files, tmp_path, capsys):
    secret = "PRIVATE_DIALOGUE_AND_TOKEN"
    files["web_json"].write_text('{"' + secret + '": 1}', encoding="utf-8")
    report = tmp_path / "report.json"
    assert check.main(arguments(files, report)) == 2
    captured = capsys.readouterr()
    assert secret not in captured.err
    assert str(tmp_path) not in captured.err
    assert not report.exists()


def test_report_cannot_overwrite_input(files):
    before = files["input"].read_bytes()
    assert check.main(arguments(files, files["input"])) == 2
    assert files["input"].read_bytes() == before


@pytest.mark.parametrize("encoding", ["utf-8-sig", "cp949"])
@pytest.mark.parametrize("batched", [False, True])
def test_actual_cli_process_matches_web_download_workflow(tmp_path, original, encoding, batched):
    """Execute real repository code with the shared Mock, not a browser/model."""
    source = tmp_path / "한글 입력.csv"
    data = csv_bytes(original).decode("utf-8-sig").encode(encoding)
    source.write_bytes(data)
    paths = {"input": source}
    for kind in ("csv", "json"):
        output = tmp_path / f"cli.{kind}"
        command = [sys.executable, "-m", "koemokit.csv_cli", "analyze", str(source),
                   "--input-format", "dialogue", "--encoding", encoding,
                   "--factory", "koemokit.csv_adapter:create_mock_conversation_analyzer",
                   "--output", str(output)]
        if batched:
            command += ["--batch", "--batch-size", "2"]
        process = subprocess.run(command, cwd=ROOT, capture_output=True, timeout=30)
        assert process.returncode == 0, process.stderr.decode("utf-8", errors="replace")
        paths[f"cli_{kind}"] = output
    report = analyze_dialogue_upload(data, load_conversation_predictor(), encoding=encoding)
    for kind, payload in (("csv", report.csv_data), ("json", report.json_data)):
        path = tmp_path / f"workflow.{kind}"
        path.write_bytes(payload)
        paths[f"web_{kind}"] = path
    compared = verify(paths, allow_mock=True, input_encoding=encoding)
    assert compared["rows"] == len(original)
    assert compared["reported_model_type"] == "mock"
    assert compared["browser_actions_verified"] is False
    output_report = tmp_path / "check.json"
    process = subprocess.run([sys.executable, "-m", "koemokit.download_check",
                              *arguments(paths, output_report, allow_mock=True),
                              "--input-encoding", encoding],
                             cwd=ROOT, capture_output=True, timeout=30)
    assert process.returncode == 0, process.stderr
    assert json.loads(output_report.read_bytes())["reported_model_type"] == "mock"
