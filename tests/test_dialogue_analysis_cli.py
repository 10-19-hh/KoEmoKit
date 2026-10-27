"""Exercise complete dialogue CSV commands through actual Python processes."""
import csv
import io
import json
from pathlib import Path
import subprocess
import sys

import pytest

from koemokit.csv_io import write_csv
from koemokit.dialogue_batch import read_dialogue_results_csv


ROOT = Path(__file__).resolve().parents[1]
FACTORY = "koemokit.csv_adapter:create_mock_conversation_analyzer"


def run_cli(*arguments):
    return subprocess.run(
        [sys.executable, "-m", "koemokit.csv_cli", *map(str, arguments)],
        cwd=ROOT, capture_output=True, encoding="utf-8", check=False, timeout=30,
    )


@pytest.mark.parametrize("extension", ["csv", "json"])
@pytest.mark.parametrize("use_batch", [False, True])
def test_dialogue_analyze_saves_one_result_per_original_row(tmp_path, extension, use_batch):
    source = tmp_path / "사용자 대화.csv"
    original = [
        {"id": "001", "hs01": " 내일 발표가 있어. ", "hs02": "실수할까 봐 걱정돼.",
         "hs03": "", "text": "원래 추가 컬럼", "note": "NA"},
        {"id": "002", "hs01": " 내일 발표가 있어. ", "hs02": "실수할까 봐 걱정돼.",
         "hs03": "", "text": "수정하지 않을 컬럼", "note": "False"},
        {"id": "003", "hs01": "오늘 일을 끝냈어.", "hs02": "마음이 가벼워.",
         "hs03": "조금 쉬려고 해.", "text": "사용자 메모", "note": "extra"},
    ]
    write_csv(source, original)
    destination = tmp_path / f"대화 결과.{extension}"
    arguments = ["analyze", source, "--input-format", "dialogue", "--factory", FACTORY,
                 "--output", destination]
    if use_batch:
        arguments.extend(["--batch", "--batch-size", "2"])
    completed = run_cli(*arguments)
    assert completed.returncode == 0, completed.stderr
    assert "대화 CSV 분석 완료: 3행" in completed.stdout
    if extension == "csv":
        results = read_dialogue_results_csv(destination)
        summary_run = run_cli("summarize", destination, "--input-format", "dialogue")
        assert summary_run.returncode == 0, summary_run.stderr
        summary = json.loads(summary_run.stdout)
    else:
        document = json.loads(destination.read_text(encoding="utf-8"))
        results, summary = document["results"], document["summary"]
    assert len(results) == summary["total"] == 3
    assert summary["review"] == {"required": 0, "not_required": 0, "unknown": 3}
    for row, source_row in zip(results, original):
        assert {name: row[name] for name in source_row} == source_row
        assert row["model_id"] == "mock-conversation-v1"
        assert row["is_mock"] is True
        assert row["confidence"] is None and row["needs_review"] is None


def test_dialogue_cli_without_optional_column_never_creates_one(tmp_path):
    source, destination = tmp_path / "입력.csv", tmp_path / "결과.csv"
    write_csv(source, [{"id": "001", "hs01": "첫 번째 내 말", "hs02": "두 번째 내 말"}])
    completed = run_cli("analyze", source, "--input-format", "dialogue", "--factory", FACTORY,
                        "--batch", "--output", destination)
    assert completed.returncode == 0, completed.stderr
    rows = read_dialogue_results_csv(destination)
    assert "hs03" not in rows[0] and "text" not in rows[0]


def test_dialogue_cli_refuses_overwrite_and_preserves_input(tmp_path):
    source, destination = tmp_path / "입력.csv", tmp_path / "결과.csv"
    write_csv(source, [{"id": "001", "hs01": "첫 말", "hs02": "다음 말"}])
    destination.write_bytes(b"existing result")
    completed = run_cli("analyze", source, "--input-format", "dialogue", "--factory", FACTORY,
                        "--output", destination)
    assert completed.returncode == 2
    assert destination.read_bytes() == b"existing result"
    before = source.read_bytes()
    completed = run_cli("analyze", source, "--input-format", "dialogue", "--factory", FACTORY,
                        "--output", source, "--overwrite")
    assert completed.returncode == 2
    assert source.read_bytes() == before


def test_invalid_dialogue_produces_no_result_file(tmp_path):
    source, destination = tmp_path / "잘못된 입력.csv", tmp_path / "결과.json"
    source.write_text("id,hs01,hs02\n001,내 첫 말,   \n", encoding="utf-8")
    completed = run_cli("analyze", source, "--input-format", "dialogue", "--factory", FACTORY,
                        "--output", destination)
    assert completed.returncode == 2
    assert "hs02" in completed.stderr
    assert not destination.exists()


def test_text_only_factory_is_not_silently_used_for_dialogues(tmp_path):
    source, destination = tmp_path / "입력.csv", tmp_path / "결과.csv"
    write_csv(source, [{"id": "001", "hs01": "첫 말", "hs02": "다음 말"}])
    completed = run_cli("analyze", source, "--input-format", "dialogue", "--factory",
                        "koemokit.csv_adapter:create_mock_analyzer", "--output", destination)
    assert completed.returncode == 2
    assert "predict_conversation" in completed.stderr
    assert not destination.exists()


def test_existing_text_pipeline_still_saves_results(tmp_path):
    destination = tmp_path / "text.csv"
    completed = run_cli("analyze", "data/examples/sample_sentences.csv", "--factory",
                        "koemokit.csv_adapter:create_mock_analyzer", "--output", destination)
    assert completed.returncode == 0, completed.stderr
    contents = destination.read_text(encoding="utf-8-sig")
    rows = list(csv.DictReader(io.StringIO(contents)))
    assert len(rows) == 3 and all(row["model_id"] == "mock-v1" for row in rows)
