"""Conversation contract shared by model, CSV/CLI and UI contributors."""

from dataclasses import FrozenInstanceError, asdict
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from koemokit import (
    ConversationInput, EMOTION_LABELS, LABEL_SET_VERSION, MockPredictor,
    Prediction, predict_conversation, predict_conversations,
)
from koemokit.api import MAX_BATCH_SIZE
from koemokit.schema import MAX_TURN_LENGTH


class RecordingPredictor:
    def __init__(self) -> None:
        self.calls: list[ConversationInput] = []

    def predict_conversation(self, conversation: ConversationInput) -> Prediction:
        self.calls.append(conversation)
        return Prediction(conversation.text, "기쁨", 0.8, model_id="test-conversation")


def test_raw_turns_and_display_echo_are_preserved() -> None:
    conversation = ConversationInput("  첫 발화\n내용  ", "두 번째", " 세 번째 ")
    assert conversation.turns == ("  첫 발화\n내용  ", "두 번째", " 세 번째 ")
    result = predict_conversation(conversation)
    assert result.text == "  첫 발화\n내용  \n두 번째\n 세 번째 "
    assert conversation.hs01 == "  첫 발화\n내용  "
    with pytest.raises(FrozenInstanceError):
        conversation.hs01 = "변경"


@pytest.mark.parametrize("optional", [None, "", "  ", "\n\t"])
def test_optional_empty_turn_is_absent_without_mutating_input(optional: str | None) -> None:
    conversation = ConversationInput("하나", "둘", optional)
    assert conversation.hs03 == optional
    assert conversation.turns == ("하나", "둘")
    assert predict_conversation(conversation) == predict_conversation(ConversationInput("하나", "둘"))


@pytest.mark.parametrize("field", ["hs01", "hs02"])
@pytest.mark.parametrize("value", ["", "  ", "\n\t"])
def test_required_turn_must_not_be_blank(field: str, value: str) -> None:
    fields = {"hs01": "첫 발화", "hs02": "두 번째", field: value}
    with pytest.raises(ValueError, match=field):
        ConversationInput(**fields)


@pytest.mark.parametrize("field", ["hs01", "hs02", "hs03"])
@pytest.mark.parametrize("value", [42, True, b"hello"])
def test_turn_types_are_checked(field: str, value: object) -> None:
    fields = {"hs01": "첫 발화", "hs02": "두 번째", field: value}
    with pytest.raises(TypeError, match=field):
        ConversationInput(**fields)


@pytest.mark.parametrize("field", ["hs01", "hs02"])
def test_required_turn_cannot_be_none(field: str) -> None:
    with pytest.raises(TypeError, match=field):
        ConversationInput(**{"hs01": "하나", "hs02": "둘", field: None})


@pytest.mark.parametrize("field", ["hs01", "hs02", "hs03"])
def test_length_limit_is_checked_for_each_raw_turn(field: str) -> None:
    with pytest.raises(ValueError, match=field):
        ConversationInput(**{"hs01": "하나", "hs02": "둘", field: "가" * (MAX_TURN_LENGTH + 1)})
    conversation = ConversationInput(*["가" * MAX_TURN_LENGTH] * 3)
    assert len(predict_conversation(conversation).text) == MAX_TURN_LENGTH * 3 + 2


def test_mock_json_contract_keeps_existing_prediction_fields() -> None:
    result = predict_conversation(ConversationInput("오늘 일을 끝냈어.", "마음이 가벼워."))
    record = json.loads(json.dumps(asdict(result), ensure_ascii=False))
    assert set(record) == {"text", "label", "confidence", "model_id", "is_mock", "label_set_version"}
    assert result.label in EMOTION_LABELS
    assert record["confidence"] is None
    assert record["is_mock"] is True
    assert record["model_id"] == "mock-conversation-v1"
    assert record["label_set_version"] == LABEL_SET_VERSION


def test_default_batch_matches_single_and_keeps_duplicates() -> None:
    first, second = ConversationInput("하나", "둘"), ConversationInput("셋", "넷")
    items = [first, second, first]
    assert predict_conversations(items) == [predict_conversation(item) for item in items]
    assert len(predict_conversations(items)) == 3
    assert predict_conversations([]) == []


def test_adapter_receives_original_structured_turns_in_order() -> None:
    # Display text can contain newlines; do not reconstruct model input from it.
    first, second = ConversationInput("가\n나", "다"), ConversationInput("가", "나\n다")
    assert first.text == second.text
    adapter = RecordingPredictor()
    results = predict_conversations([first, second, first], predictor=adapter)
    assert adapter.calls == [first, second, first]
    assert adapter.calls[0] is first and adapter.calls[1] is second
    assert all(result.model_id == "test-conversation" and not result.is_mock for result in results)


def test_batch_checks_all_items_before_the_first_adapter_call() -> None:
    adapter = RecordingPredictor()
    with pytest.raises(TypeError, match=r"conversations\[1\]"):
        predict_conversations([ConversationInput("하나", "둘"), {"hs01": "셋", "hs02": "넷"}], predictor=adapter)
    assert adapter.calls == []


@pytest.mark.parametrize("value", [None, "문장", {"hs01": "하나", "hs02": "둘"}])
def test_single_requires_the_explicit_input_type(value: object) -> None:
    with pytest.raises(TypeError, match="ConversationInput"):
        predict_conversation(value)


@pytest.mark.parametrize("value", [None, "문장", b"bytes", iter([])])
def test_batch_requires_a_sequence(value: object) -> None:
    with pytest.raises(TypeError, match="sequence"):
        predict_conversations(value)


def test_batch_limit_precedes_adapter_calls() -> None:
    item, adapter = ConversationInput("하나", "둘"), RecordingPredictor()
    assert len(predict_conversations([item] * MAX_BATCH_SIZE)) == MAX_BATCH_SIZE
    with pytest.raises(ValueError, match="at most"):
        predict_conversations([item] * (MAX_BATCH_SIZE + 1), predictor=adapter)
    assert adapter.calls == []


@pytest.mark.parametrize("batched", [False, True])
def test_failed_adapter_is_not_replaced_with_mock(batched: bool) -> None:
    class BrokenPredictor:
        def predict_conversation(self, conversation: ConversationInput) -> Prediction:
            raise RuntimeError("conversation model unavailable")

    conversation = ConversationInput("하나", "둘")
    with pytest.raises(RuntimeError, match="unavailable"):
        if batched:
            predict_conversations([conversation], predictor=BrokenPredictor())
        else:
            predict_conversation(conversation, predictor=BrokenPredictor())


def test_fixed_mock_label_is_available_for_conversation_ui() -> None:
    mock = MockPredictor(fixed_label="무기력")
    assert predict_conversation(ConversationInput("하나", "둘"), predictor=mock).label == "무기력"


def test_conversation_mock_is_stable_in_other_processes() -> None:
    env = dict(os.environ, PYTHONPATH=str(Path(__file__).parents[1] / "src"))
    code = "from koemokit import ConversationInput,predict_conversation; print(predict_conversation(ConversationInput('하나','둘')).label)"
    results = [
        subprocess.check_output(
            [sys.executable, "-X", "utf8", "-c", code],
            env=dict(env, PYTHONHASHSEED=seed), encoding="utf-8",
        ).strip()
        for seed in ("1", "2")
    ]
    assert results == [predict_conversation(ConversationInput("하나", "둘")).label] * 2
