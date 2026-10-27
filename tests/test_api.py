"""Contract checks that UI and CSV/CLI integrations rely on."""

import json
import os
from pathlib import Path
import subprocess
import sys
from dataclasses import asdict

import pytest

from koemokit import EMOTION_LABELS, MockPredictor, Prediction, predict, predict_batch
from koemokit.api import MAX_BATCH_SIZE
from koemokit.predictors import MAX_TEXT_LENGTH


class RecordingPredictor:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def predict(self, text: str) -> Prediction:
        self.calls.append(text)
        return Prediction(text, "기쁨", 0.75, model_id="test-adapter")


def test_mock_metadata_and_json_contract() -> None:
    result = predict("  반가워요 🙂  ")
    serialized = json.loads(json.dumps(asdict(result), ensure_ascii=False))
    assert serialized["text"] == "  반가워요 🙂  "
    assert result.label in EMOTION_LABELS
    assert serialized["is_mock"] is True
    assert serialized["confidence"] is None
    assert serialized["model_id"] == "mock-v1"
    assert serialized["label_set_version"] == "remind-coarse-v2"


def test_mock_stays_stable_across_processes() -> None:
    env = dict(os.environ, PYTHONPATH=str(Path(__file__).parents[1] / "src"))
    code = "from koemokit import predict; print(predict('안녕하세요').label)"
    labels = [
        subprocess.check_output(
            [sys.executable, "-X", "utf8", "-c", code],
            env=dict(env, PYTHONHASHSEED=seed), encoding="utf-8",
        ).strip()
        for seed in ("1", "2")
    ]
    assert labels == [predict("안녕하세요").label] * 2


@pytest.mark.parametrize("label", EMOTION_LABELS)
def test_fixed_label_can_exercise_each_ui_state(label: str) -> None:
    assert predict("테스트", predictor=MockPredictor(fixed_label=label)).label == label


def test_unsupported_fixed_label_is_rejected() -> None:
    with pytest.raises(ValueError):
        MockPredictor(fixed_label="상처")


def test_batch_preserves_order_duplicates_and_injected_backend() -> None:
    predictor = RecordingPredictor()
    texts = ["첫 문장", "두 번째", "첫 문장"]
    results = predict_batch(texts, predictor=predictor)
    assert predictor.calls == texts
    assert [result.text for result in results] == texts
    assert all(result.model_id == "test-adapter" for result in results)
    assert all(not result.is_mock for result in results)
    assert predict_batch([]) == []


def test_batch_validates_every_row_before_any_inference() -> None:
    predictor = RecordingPredictor()
    with pytest.raises(ValueError, match=r"texts\[1\]"):
        predict_batch(["정상", "  "], predictor=predictor)
    assert predictor.calls == []


@pytest.mark.parametrize("value", [None, 1, True, b"text"])
def test_non_string_single_input_is_rejected(value: object) -> None:
    with pytest.raises(TypeError):
        predict(value)


@pytest.mark.parametrize("value", ["", " ", "\t\n"])
def test_blank_single_input_is_rejected(value: str) -> None:
    with pytest.raises(ValueError):
        predict(value)


@pytest.mark.parametrize("value", ["문장", b"text", None, iter(["문장"])])
def test_batch_rejects_non_sequence_and_accidental_single_string(value: object) -> None:
    with pytest.raises(TypeError):
        predict_batch(value)


def test_input_boundaries() -> None:
    assert predict("가" * MAX_TEXT_LENGTH).text == "가" * MAX_TEXT_LENGTH
    with pytest.raises(ValueError):
        predict("가" * (MAX_TEXT_LENGTH + 1))
    assert len(predict_batch(["가"] * MAX_BATCH_SIZE)) == MAX_BATCH_SIZE
    with pytest.raises(ValueError):
        predict_batch(["가"] * (MAX_BATCH_SIZE + 1))


def test_backend_errors_are_not_disguised_as_mock_results() -> None:
    class BrokenPredictor:
        def predict(self, text: str) -> Prediction:
            raise RuntimeError("model unavailable")

    with pytest.raises(RuntimeError, match="model unavailable"):
        predict("문장", predictor=BrokenPredictor())
