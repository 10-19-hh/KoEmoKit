"""Exercise command-line Unicode output through real redirected streams."""

import json
import os
from pathlib import Path
import subprocess
import sys


def run_cli(*arguments: str) -> subprocess.CompletedProcess[str]:
    environment = os.environ.copy()
    environment.pop("PYTHONIOENCODING", None)
    # Do not rely on Python's optional UTF-8 mode to make the CLI succeed.
    environment["PYTHONUTF8"] = "0"
    return subprocess.run(
        [sys.executable, "-m", "koemokit.csv_cli", *arguments],
        cwd=Path(__file__).resolve().parents[1],
        env=environment,
        capture_output=True,
        encoding="utf-8",
        check=False,
        timeout=30,
    )


def test_validate_prints_korean_without_utf8_flag(tmp_path):
    source = tmp_path / "한글 입력.csv"
    source.write_text("id,text\n001,오늘은 기분이 좋아요.\n", encoding="utf-8")

    completed = run_cli("validate", str(source))

    assert completed.returncode == 0, completed.stderr
    assert "CSV 검증 완료: 1행" in completed.stdout
    assert completed.stderr == ""


def test_invalid_csv_reports_korean_without_encoding_failure(tmp_path):
    source = tmp_path / "잘못된 입력.csv"
    source.write_text("id,text\n001,\n", encoding="utf-8")

    completed = run_cli("validate", str(source))

    assert completed.returncode == 2
    assert "오류:" in completed.stderr
    assert "빈 값이 아닌 문자열" in completed.stderr
    assert "UnicodeEncodeError" not in completed.stderr


def test_missing_korean_path_is_reported_readably(tmp_path):
    source = tmp_path / "없는 파일.csv"

    completed = run_cli("validate", str(source))

    assert completed.returncode == 2
    assert "오류:" in completed.stderr
    assert "없는 파일.csv" in completed.stderr
    assert "UnicodeEncodeError" not in completed.stderr


def test_summarize_emits_readable_korean_json(tmp_path):
    source = tmp_path / "분석 결과.csv"
    source.write_text(
        "id,text,emotion,confidence,needs_review\n"
        "001,오늘은 기분이 좋아요.,기쁨,,\n",
        encoding="utf-8",
    )

    completed = run_cli("summarize", str(source))

    assert completed.returncode == 0, completed.stderr
    summary = json.loads(completed.stdout)
    assert summary["total"] == 1
    assert summary["emotions"][0]["emotion"] == "기쁨"
    assert summary["review"]["unknown"] == 1
