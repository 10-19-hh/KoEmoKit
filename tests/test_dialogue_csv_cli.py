"""User-facing dialogue validation through the actual command-line entry point."""
from pathlib import Path
import subprocess
import sys

import pytest

from koemokit.dialogue_csv import read_dialogue_csv


def run_cli(*arguments):
    return subprocess.run(
        [sys.executable, "-m", "koemokit.csv_cli", *map(str, arguments)],
        cwd=Path(__file__).resolve().parents[1], capture_output=True,
        encoding="utf-8", check=False, timeout=30,
    )


def test_validate_dialogue_example_without_utf8_flag():
    completed = run_cli("validate", "data/examples/sample_dialogues.csv",
                        "--input-format", "dialogue")
    assert completed.returncode == 0, completed.stderr
    assert "대화 CSV 검증 완료: 3행" in completed.stdout


def test_text_validation_default_is_unchanged():
    completed = run_cli("validate", "data/examples/sample_sentences.csv")
    assert completed.returncode == 0, completed.stderr
    assert "CSV 검증 완료: 3행" in completed.stdout
    assert "대화 CSV" not in completed.stdout


@pytest.mark.parametrize("encoding", ["utf-8-sig", "cp949"])
def test_validate_dialogue_with_korean_path_and_no_optional_column(tmp_path, encoding):
    source = tmp_path / "대화 입력.csv"
    source.write_text("id,hs01,hs02\n001,첫 발화,두 번째 발화\n", encoding=encoding)
    completed = run_cli("validate", source, "--input-format", "dialogue", "--encoding", encoding)
    assert completed.returncode == 0, completed.stderr
    assert "1행" in completed.stdout


def test_missing_required_utterance_reports_column_and_fails(tmp_path):
    source = tmp_path / "누락 입력.csv"
    source.write_text("id,hs01,hs02\n001,첫 발화,   \n", encoding="utf-8")
    completed = run_cli("validate", source, "--input-format", "dialogue")
    assert completed.returncode == 2
    assert "hs02" in completed.stderr
    assert "Traceback" not in completed.stderr


def test_current_text_analyzer_does_not_treat_dialogue_as_a_sentence(tmp_path):
    output = tmp_path / "result.csv"
    completed = run_cli("analyze", "data/examples/sample_dialogues.csv", "--factory",
                        "koemokit.csv_adapter:create_mock_analyzer", "--output", output)
    assert completed.returncode == 2
    assert "text" in completed.stderr
    assert not output.exists()


def test_dialogue_example_preserves_ids_and_optional_cell(tmp_path):
    from koemokit.csv_io import write_csv
    source = Path(__file__).resolve().parents[1] / "data/examples/sample_dialogues.csv"
    rows = read_dialogue_csv(source)
    assert [row["id"] for row in rows] == ["001", "002", "003"]
    assert rows[1]["hs03"] == ""
    destination = tmp_path / "다시 저장.csv"
    write_csv(destination, rows)
    assert read_dialogue_csv(destination) == rows
