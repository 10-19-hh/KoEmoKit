"""Reusable upload workflow for the CSV web page, without UI or model state."""
from __future__ import annotations

from dataclasses import dataclass
import importlib
from io import BytesIO
from typing import cast

from .csv_adapter import create_mock_conversation_analyzer
from .csv_io import csv_bytes
from .dialogue_batch import (
    analyze_dialogue_rows,
    dialogue_results_json_bytes,
    summarize_dialogue_results,
)
from .dialogue_csv import read_dialogue_csv
from .predictors import ConversationPredictor
from .schema import EMOTION_LABELS


@dataclass(frozen=True)
class DialogueReport:
    """One completed run and the downloads made from that same result set."""

    results: list[dict[str, object]]
    summary: dict[str, object]
    csv_data: bytes
    json_data: bytes


class PredictorConfigurationError(ValueError):
    """A server-provided predictor factory cannot satisfy the conversation API."""


def load_conversation_predictor(
    factory_spec: str | None = None,
) -> ConversationPredictor:
    """Load a trusted server setting of ``module:function``, or explicit Mock.

    Only an absent setting (None) selects Mock. An empty or broken setting
    raises with a safe UI message and retains the original exception as cause.
    Callers own caching and must never accept this setting from an upload form.
    """
    try:
        if factory_spec is None:
            factory = create_mock_conversation_analyzer
        else:
            if not isinstance(factory_spec, str):
                raise TypeError("The factory setting must be a string")
            parts = factory_spec.split(":")
            if len(parts) != 2:
                raise ValueError("Expected module:function")
            module_name, factory_name = parts
            if not all(part.isidentifier() for part in module_name.split(".")) \
                    or not factory_name.isidentifier():
                raise ValueError("Expected module:function")
            factory = getattr(importlib.import_module(module_name), factory_name)
        if not callable(factory):
            raise TypeError("The configured factory is not callable")
        predictor = factory()
        if not callable(getattr(predictor, "predict_conversation", None)):
            raise TypeError("The predictor must implement predict_conversation")
    except Exception as exc:
        raise PredictorConfigurationError("분석기 설정을 확인해 주세요.") from exc
    return cast(ConversationPredictor, predictor)


def analyze_dialogue_upload(
    data: bytes, predictor: ConversationPredictor, *, encoding: str = "utf-8-sig",
) -> DialogueReport:
    """Validate an entire upload, then analyze each structured conversation once.

    The existing reader enforces the 20 MiB and 100,000-row limits. Provider
    failures propagate without a partial report or a switch to Mock.
    """
    if not isinstance(data, bytes):
        raise TypeError("업로드 데이터는 bytes여야 합니다.")
    rows = read_dialogue_csv(BytesIO(data), encoding=encoding)
    results = analyze_dialogue_rows(
        rows, predictor, use_batch=True, labels=EMOTION_LABELS,
    )
    summary = summarize_dialogue_results(results, labels=EMOTION_LABELS)
    return DialogueReport(
        results=results,
        summary=summary,
        csv_data=csv_bytes(results),
        json_data=dialogue_results_json_bytes(results, labels=EMOTION_LABELS),
    )
