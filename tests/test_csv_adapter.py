"""Shared mock, CSV batch, and CLI integration without external models."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

from koemokit import api
from koemokit.batch import PredictionError, analyze_rows, read_results_csv
from koemokit.csv_adapter import PredictorAdapter, create_mock_analyzer
from koemokit.csv_io import write_csv
from koemokit.schema import LABEL_SET_VERSION, Prediction


@pytest.fixture
def sample_rows():
    return [
        {"id": "001", "text": "오늘은 기분이 어떨까?", "note": "첫 문장"},
        {"id": "002", "text": "오늘은 기분이 어떨까?", "note": "중복 문장"},
        {"id": "003", "text": "내일 할 일을 정리했다.", "note": "다른 문장"},
    ]


def test_team_mock_batch_matches_single_and_preserves_repeated_text(sample_rows):
    analyzer = create_mock_analyzer()
    single = analyze_rows(sample_rows, analyzer)
    batched = analyze_rows(sample_rows, analyzer, use_batch=True, batch_size=2)
    assert single == batched
    assert [row["id"] for row in batched] == ["001", "002", "003"]
    assert [row["note"] for row in batched] == [row["note"] for row in sample_rows]
    assert all(row["is_mock"] is True and row["model_id"] == "mock-v1" for row in batched)
    assert all(row["confidence"] is None and row["needs_review"] is None for row in batched)


def test_adapter_uses_supplied_predictor_for_single_and_batch():
    class SuppliedPredictor:
        def predict(self, text):
            return Prediction(text, "기쁨", 0.75, model_id="test-predictor", is_mock=False)

    analyzer = PredictorAdapter(SuppliedPredictor())
    text = "테스트 입력"
    assert analyzer.predict_batch([text, text]) == [analyzer.predict(text)] * 2
    assert analyzer.predict(text).model_id == "test-predictor"


def test_adapter_never_replaces_failed_predictor_with_mock(sample_rows):
    class BrokenPredictor:
        def predict(self, text):
            raise RuntimeError("predictor unavailable")

    with pytest.raises(PredictionError) as failure:
        analyze_rows(sample_rows, PredictorAdapter(BrokenPredictor()), use_batch=True)
    assert isinstance(failure.value.__cause__, RuntimeError)


def test_adapter_keeps_shared_api_batch_limit():
    with pytest.raises(ValueError, match="at most"):
        create_mock_analyzer().predict_batch(["입력"] * (api.MAX_BATCH_SIZE + 1))


@pytest.mark.parametrize("suffix", ["csv", "json"])
def test_cli_runs_team_mock_batches_and_persists_metadata(tmp_path, sample_rows, suffix):
    source = tmp_path / "입력 문장.csv"
    destination = tmp_path / f"분석 결과.{suffix}"
    write_csv(source, sample_rows)
    completed = subprocess.run(
        [sys.executable, "-m", "koemokit.csv_cli", "analyze", str(source),
         "--factory", "koemokit.csv_adapter:create_mock_analyzer", "--batch",
         "--batch-size", "2", "--output", str(destination)],
        cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True,
        encoding="utf-8", check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert "CSV 분석 완료: 3행" in completed.stdout
    if suffix == "csv":
        results = read_results_csv(destination)
    else:
        document = json.loads(destination.read_text(encoding="utf-8"))
        results = document["results"]
        assert document["summary"]["total"] == len(sample_rows)
    assert [row["id"] for row in results] == ["001", "002", "003"]
    assert [row["text"] for row in results] == [row["text"] for row in sample_rows]
    for row in results:
        assert row["is_mock"] is True
        assert row["model_id"] == "mock-v1"
        assert row["label_set_version"] == LABEL_SET_VERSION
        assert row["confidence"] is None
        assert row["needs_review"] is None
