"""Exercise the integration verifier with actual CLI processes and fixtures."""
import importlib.util
import json
import os
from pathlib import Path

import pytest

from koemokit.csv_io import write_csv
from koemokit.dialogue_batch import read_dialogue_results_csv
from koemokit.schema import EMOTION_LABELS, LABEL_SET_VERSION

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "dialogue_integration_verifier", ROOT / "examples/verify_dialogue_integration.py",
)
verifier = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(verifier)


@pytest.fixture
def source(tmp_path):
    path = tmp_path / "대화 입력.csv"
    rows = [
        {"id": "001", "hs01": ' 첫 말\n"인용" ', "hs02": "다음 말, 이어서",
         "hs03": "", "text": "사용자 추가 컬럼", "note": "NA"},
        {"id": "002", "hs01": ' 첫 말\n"인용" ', "hs02": "다음 말, 이어서",
         "hs03": "   ", "text": "False", "note": "001"},
        {"id": "003", "hs01": "발표를 끝냈어.", "hs02": "마음이 가벼워.",
         "hs03": "조금 쉬려고.", "text": "원본 유지", "note": "메모"},
    ]
    write_csv(path, rows)
    return path, rows


def factory_module(tmp_path, monkeypatch, expression="Prediction(c.text, '기쁨', 0.8, model_id='fixture-model', is_mock=False)", *, setup=""):
    module = tmp_path / "integration_fixture.py"
    module.write_text(
        "import sys\nfrom koemokit.schema import Prediction\n"
        "class Predictor:\n"
        "    def predict_conversation(self, c):\n"
        f"        return {expression}\n"
        "def create():\n"
        + "".join(f"    {line}\n" for line in setup.splitlines())
        + "    return Predictor()\n",
        encoding="utf-8",
    )
    current = os.environ.get("PYTHONPATH")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path) + (os.pathsep + current if current else ""))
    return "integration_fixture:create"


def run(source, output, factory, *extra):
    return verifier.main(["--input", str(source), "--output-dir", str(output),
                          "--factory", factory, *extra])


def test_real_fixture_four_paths_preserve_originals_and_hashes(source, tmp_path, monkeypatch, capsys):
    path, original = source
    before = path.read_bytes()
    factory = factory_module(tmp_path, monkeypatch, setup="print('PRIVATE_PROVIDER_LOG')")
    output = tmp_path / "검증 결과"
    assert run(path, output, factory) == 0
    printed = capsys.readouterr()
    assert "검증 통과" in printed.out
    assert "PRIVATE_PROVIDER_LOG" not in printed.out + printed.err
    report = json.loads((output / "verification_report.json").read_text(encoding="utf-8"))
    assert report["status"] == "passed" and report["reported_model_type"] == "real"
    assert report["performance_evaluation"] is False
    assert report["model_id"] == "fixture-model" and report["label_set_version"] == LABEL_SET_VERSION
    assert report["input"]["rows"] == 3 and report["confidence_tolerance"] == 1e-6
    assert set(report["file_sha256"]) == {"input.csv", "single.csv", "single.json", "batch.csv", "batch.json"}
    for name, digest in report["file_sha256"].items():
        assert verifier._sha256(output / name) == digest
    results = read_dialogue_results_csv(output / "single.csv")
    for row, original_row in zip(results, original):
        assert {key: row[key] for key in original_row} == original_row
        assert row["emotion"] in EMOTION_LABELS and row["is_mock"] is False
    assert path.read_bytes() == (output / "input.csv").read_bytes() == before


def test_mock_is_rejected_by_default_and_explicit_option_marks_mock(source, tmp_path, capsys):
    path, _ = source
    factory = "koemokit.csv_adapter:create_mock_conversation_analyzer"
    rejected = tmp_path / "reject_mock"
    assert run(path, rejected, factory) == 2
    assert "Mock" in capsys.readouterr().err
    assert not (rejected / "verification_report.json").exists()
    accepted = tmp_path / "explicit_mock"
    assert run(path, accepted, factory, "--allow-mock") == 0
    report = json.loads((accepted / "verification_report.json").read_text(encoding="utf-8"))
    assert report["reported_model_type"] == "mock" and report["allow_mock"] is True
    assert "Mock 테스트" in capsys.readouterr().out


@pytest.mark.parametrize("setup", [
    "raise RuntimeError('PRIVATE_CREDENTIAL')",
    "return type('Broken', (), {'predict_conversation': lambda self, c: 1 / 0})()",
])
def test_failed_factory_or_inference_has_no_pass_report_or_provider_logs(source, tmp_path, monkeypatch, capsys, setup):
    path, _ = source
    factory = factory_module(tmp_path, monkeypatch, setup="print('PRIVATE_CREDENTIAL')\n" + setup)
    output = tmp_path / "failure"
    assert run(path, output, factory) == 2
    printed = capsys.readouterr()
    assert "PRIVATE_CREDENTIAL" not in printed.out + printed.err
    assert not (output / "verification_report.json").exists()


@pytest.mark.parametrize("fields", [
    "confidence=None, model_id='fixture', is_mock=False",
    "confidence=0.8, model_id='fixture', is_mock=None",
    "confidence=0.8, model_id='unspecified', is_mock=False",
    "confidence=0.8, model_id='fixture', is_mock=False, label_set_version='wrong-version'",
])
def test_missing_real_score_or_model_metadata_cannot_pass(source, tmp_path, monkeypatch, fields):
    path, _ = source
    factory = factory_module(tmp_path, monkeypatch, f"Prediction(c.text, '기쁨', {fields})")
    output = tmp_path / "bad_contract"
    assert run(path, output, factory) == 2
    assert not (output / "verification_report.json").exists()


@pytest.mark.parametrize("difference, expected", [(0.5e-6, 0), (2e-6, 2)])
def test_single_batch_score_tolerance(source, tmp_path, monkeypatch, difference, expected):
    path, _ = source
    expression = ("Prediction(c.text, '기쁨', 0.8 + " + str(difference)
                  + " * ('--batch' in sys.argv), model_id='fixture', is_mock=False)")
    factory = factory_module(tmp_path, monkeypatch, expression)
    output = tmp_path / "compare"
    assert run(path, output, factory) == expected
    assert (output / "verification_report.json").exists() is (expected == 0)


def test_original_cell_corruption_is_detected_before_pass_report(source, tmp_path, monkeypatch):
    path, _ = source
    factory = factory_module(tmp_path, monkeypatch)
    actual_run = verifier._run_cli

    def corrupt_output(arguments, timeout):
        actual_run(arguments, timeout)
        output = Path(arguments[arguments.index("--output") + 1])
        rows = read_dialogue_results_csv(output)
        rows[0]["note"] = "lost original value"
        write_csv(output, rows, overwrite=True)

    monkeypatch.setattr(verifier, "_run_cli", corrupt_output)
    output = tmp_path / "corrupt"
    assert run(path, output, factory) == 2
    assert not (output / "verification_report.json").exists()


def test_json_summary_corruption_cannot_produce_pass_report(source, tmp_path, monkeypatch):
    path, _ = source
    factory = factory_module(tmp_path, monkeypatch)
    actual_run = verifier._run_cli

    def corrupt_summary(arguments, timeout):
        actual_run(arguments, timeout)
        output = Path(arguments[arguments.index("--output") + 1])
        if output.suffix == ".json":
            document = json.loads(output.read_text(encoding="utf-8"))
            document["summary"]["total"] += 1
            output.write_text(json.dumps(document, ensure_ascii=False), encoding="utf-8")

    monkeypatch.setattr(verifier, "_run_cli", corrupt_summary)
    output = tmp_path / "bad_summary"
    assert run(path, output, factory) == 2
    assert not (output / "verification_report.json").exists()


def test_later_cli_cannot_change_already_verified_artifact_and_still_pass(source, tmp_path, monkeypatch):
    path, _ = source
    factory = factory_module(tmp_path, monkeypatch)
    actual_run = verifier._run_cli

    def change_previous_artifact(arguments, timeout):
        actual_run(arguments, timeout)
        output = Path(arguments[arguments.index("--output") + 1])
        if output.name == "batch.json":
            (output.parent / "single.csv").write_bytes(b"changed after its validation")

    monkeypatch.setattr(verifier, "_run_cli", change_previous_artifact)
    output = tmp_path / "late_corruption"
    assert run(path, output, factory) == 2
    assert (output / "batch.json").exists()
    assert not (output / "verification_report.json").exists()


def test_existing_output_directory_is_never_changed(source, tmp_path):
    path, _ = source
    output = tmp_path / "existing"
    output.mkdir()
    sentinel = output / "keep.txt"
    sentinel.write_bytes(b"keep this")
    assert run(path, output, "koemokit.csv_adapter:create_mock_conversation_analyzer") == 2
    assert list(output.iterdir()) == [sentinel] and sentinel.read_bytes() == b"keep this"


def test_malformed_factory_fails_without_echoing_value_or_creating_output(source, tmp_path, capsys):
    path, _ = source
    output = tmp_path / "bad_factory"
    assert run(path, output, "PRIVATE_CREDENTIAL:bad:factory") == 2
    assert "PRIVATE_CREDENTIAL" not in capsys.readouterr().err
    assert not output.exists()
