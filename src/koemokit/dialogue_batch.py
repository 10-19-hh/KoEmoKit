"""Structured conversation inference and lossless dialogue CSV results."""
from __future__ import annotations

import json
from collections.abc import Sequence

from . import api
from .batch import (
    BASE_RESULT_COLUMNS, RESULT_COLUMNS, PredictionError, _labels, _score,
    emotion_statistics, normalize_prediction,
)
from .csv_io import CSVValidationError, Rows, Source, _records
from .dialogue_csv import read_dialogue_csv, validate_dialogue_rows
from .predictors import ConversationPredictor
from .schema import ConversationInput


def conversations_from_rows(rows: Rows) -> list[ConversationInput]:
    """Validate every row first, then retain its two or three ordered turns.

    Only an absent hs03 becomes None. A present empty or whitespace-only hs03
    remains unchanged; ConversationInput.turns treats it as an absent turn.
    """
    validate_dialogue_rows(rows)
    conversations = []
    for number, row in enumerate(rows, 1):
        try:
            conversations.append(ConversationInput(
                hs01=row["hs01"], hs02=row["hs02"], hs03=row.get("hs03"),
            ))
        except (TypeError, ValueError) as exc:
            raise CSVValidationError(f"데이터 {number}번째 행: {exc}") from exc
    return conversations


def analyze_dialogue_rows(
    rows: Rows, predictor: ConversationPredictor, *,
    labels: Sequence[str] | None = None, review_threshold: float | None = None,
    use_batch: bool = False, batch_size: int = 32,
) -> list[dict[str, object]]:
    """Return one prediction per conversation or raise without partial output.

    The explicit predictor must implement predict_conversation. Both modes use
    the shared conversation API; no text-only inference or fallback is used.
    Echoed text is checked against ConversationInput.text when provided. A
    mapping without an echo cannot independently prove prediction ordering.
    Original cells, including an unrelated text column, are left unchanged.
    """
    conversations = conversations_from_rows(rows)
    allowed = _labels(labels)
    threshold = None if review_threshold is None else _score(review_threshold)
    if type(use_batch) is not bool:
        raise ValueError("use_batch는 bool이어야 합니다.")
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size는 양의 정수여야 합니다.")
    if use_batch and batch_size > api.MAX_BATCH_SIZE:
        raise ValueError(f"batch_size는 {api.MAX_BATCH_SIZE} 이하여야 합니다.")
    if set(rows[0]).intersection(RESULT_COLUMNS):
        raise CSVValidationError("입력에 결과 컬럼이 이미 있습니다. 덮어쓰지 않습니다.")
    if not callable(getattr(predictor, "predict_conversation", None)):
        raise TypeError("예측기에 predict_conversation 메서드가 필요합니다.")

    results: list[dict[str, object]] = []
    step = batch_size if use_batch else 1
    for start in range(0, len(conversations), step):
        group = conversations[start:start + step]
        try:
            raw = (
                api.predict_conversations(group, predictor=predictor)
                if use_batch else
                [api.predict_conversation(group[0], predictor=predictor)]
            )
        except Exception as exc:
            raise PredictionError(
                f"데이터 {start + 1}번째 행부터 대화 모델 호출에 실패했습니다."
            ) from exc
        if isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence) or len(raw) != len(group):
            raise PredictionError(
                f"데이터 {start + 1}번째 행부터: 대화 예측 개수가 입력 개수와 다르거나 "
                "반환 형식이 잘못되었습니다."
            )
        for offset, (conversation, prediction) in enumerate(zip(group, raw)):
            number = start + offset + 1
            try:
                normalized = normalize_prediction(
                    prediction, text=conversation.text, labels=allowed,
                    review_threshold=threshold,
                )
            except PredictionError as exc:
                raise PredictionError(f"데이터 {number}번째 행: {exc}") from exc
            results.append({**rows[number - 1], **normalized})
    return results


def validate_dialogue_results(
    rows: Rows, *, labels: Sequence[str] | None = None,
) -> list[dict[str, object]]:
    """Validate saved predictions against their original structured dialogue.

    Legacy results may omit metadata columns; those values become None.
    A text column is optional input data and is never used as a turn or echo.
    """
    allowed = _labels(labels)
    conversations = conversations_from_rows(rows)
    if not set(BASE_RESULT_COLUMNS).issubset(rows[0]):
        raise PredictionError("결과에는 emotion, confidence, needs_review가 필요합니다.")
    checked = []
    for number, (row, conversation) in enumerate(zip(rows, conversations), 1):
        fields = {name: row.get(name) for name in RESULT_COLUMNS}
        try:
            normalized = normalize_prediction(fields, text=conversation.text, labels=allowed)
        except PredictionError as exc:
            raise PredictionError(f"데이터 {number}번째 행: {exc}") from exc
        checked.append({**row, **normalized})
    return checked


def read_dialogue_results_csv(
    source: Source, *, encoding: str = "utf-8-sig", labels: Sequence[str] | None = None,
    max_bytes: int = 20 * 1024 * 1024,
) -> list[dict[str, object]]:
    """Restore result types and original cells, with a 20 MiB default limit.

    Callers reading expanded exports can explicitly raise max_bytes. Seekable
    streams retain their cursor on both success and size-limit rejection.
    """
    rows = [dict(row) for row in read_dialogue_csv(
        source, encoding=encoding, max_bytes=max_bytes,
    )]
    for number, row in enumerate(rows, 1):
        if not set(BASE_RESULT_COLUMNS).issubset(row):
            raise PredictionError("대화 결과 CSV에 필요한 컬럼이 없습니다.")
        try:
            row["confidence"] = None if row["confidence"] == "" else float(row["confidence"])
            flags = {"": None, "true": True, "false": False}
            row["needs_review"] = flags[row["needs_review"].lower()]
            row["is_mock"] = flags[row.get("is_mock", "").lower()]
            for name in ("model_id", "label_set_version"):
                row[name] = None if row.get(name, "") == "" else row[name]
        except (ValueError, KeyError) as exc:
            raise PredictionError(
                f"데이터 {number}번째 행: 점수 또는 bool 표시가 잘못되었습니다."
            ) from exc
    return validate_dialogue_results(rows, labels=labels)


def summarize_dialogue_results(
    rows: Rows, *, labels: Sequence[str] | None = None,
) -> dict[str, object]:
    """Count each conversation once, retaining unknown review decisions."""
    _records(rows)
    checked = validate_dialogue_results(rows, labels=labels) if rows else []
    review = {"required": 0, "not_required": 0, "unknown": 0}
    for row in checked:
        flag = row["needs_review"]
        review["unknown" if flag is None else "required" if flag else "not_required"] += 1
    return {
        "total": len(checked), "emotions": emotion_statistics(checked, labels=labels),
        "review": review,
    }


def dialogue_results_json_bytes(
    rows: Rows, *, labels: Sequence[str] | None = None,
) -> bytes:
    """Serialize original dialogue, prediction metadata, and summary as UTF-8."""
    checked = validate_dialogue_results(rows, labels=labels)
    document = {"results": checked, "summary": summarize_dialogue_results(checked, labels=labels)}
    return (json.dumps(document, ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode("utf-8")
