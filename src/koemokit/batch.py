"""CSV파트: model adapters, batch processing, and descriptive statistics.

Does not train a model, choose emotion labels, or select a review threshold.
"""
from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Mapping, Sequence
from numbers import Real
from typing import Protocol

from .csv_io import CSVValidationError, Rows, Source, _records, read_csv, validate_input
from .schema import Prediction

BASE_RESULT_COLUMNS = ("emotion", "confidence", "needs_review")
METADATA_COLUMNS = ("model_id", "is_mock", "label_set_version")
RESULT_COLUMNS = BASE_RESULT_COLUMNS + METADATA_COLUMNS


class PredictionError(CSVValidationError):
    """Model output does not match the agreed interface."""


class Analyzer(Protocol):
    def predict(self, text: str) -> Prediction | Mapping[str, object]: ...


def _labels(labels: Sequence[str] | None) -> list[str] | None:
    if labels is None:
        return None
    if isinstance(labels, (str, bytes)) or not isinstance(labels, Sequence):
        raise ValueError("labels는 라벨 목록이어야 합니다.")
    result = list(labels)
    if not result or any(not isinstance(x, str) or not x.strip() or x != x.strip()
                         or any(c in x for c in "\x00\r\n") for x in result):
        raise ValueError("labels에 유효한 감정 이름을 넣어 주세요.")
    if len(result) != len(set(result)):
        raise ValueError("labels에 중복 항목이 있습니다.")
    return result


def _score(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise PredictionError("점수는 bool/문자열이 아닌 0~1 숫자여야 합니다.")
    try:
        number = float(value)
    except (ValueError, OverflowError) as exc:
        raise PredictionError("점수를 유한한 숫자로 변환할 수 없습니다.") from exc
    if not math.isfinite(number) or not 0 <= number <= 1:
        raise PredictionError("점수는 유한한 0~1 숫자여야 합니다.")
    return number


def _metadata_text(value: object, name: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip() or value != value.strip() \
            or any(c in value for c in "\x00\r\n"):
        raise PredictionError(f"{name}는 비어 있지 않은 문자열 또는 None이어야 합니다.")
    return value


def normalize_prediction(raw: Prediction | Mapping[str, object], *, text: str,
                         labels: Sequence[str] | None = None,
                         review_threshold: float | None = None) -> dict[str, object]:
    """Map label to emotion and keep model/mock metadata; missing means None.

    An explicit model review flag takes precedence. An explicit threshold is
    used only for a missing flag and an available score (strictly less than).
    """
    allowed = _labels(labels)
    threshold = None if review_threshold is None else _score(review_threshold)
    if isinstance(raw, Prediction):
        fields = {"text": raw.text, "label": raw.label, "confidence": raw.confidence,
                  "model_id": raw.model_id, "is_mock": raw.is_mock,
                  "label_set_version": raw.label_set_version}
    elif isinstance(raw, Mapping):
        fields = raw
    else:
        raise PredictionError("예측 결과는 Prediction 또는 딕셔너리여야 합니다.")
    if "text" in fields and fields["text"] != text:
        raise PredictionError("예측 결과의 text가 입력 문장과 다릅니다. 순서를 확인하세요.")
    if "label" in fields and "emotion" in fields and fields["label"] != fields["emotion"]:
        raise PredictionError("label과 emotion 값이 서로 다릅니다.")
    emotion = fields.get("label", fields.get("emotion"))
    if not isinstance(emotion, str) or not emotion.strip() or emotion != emotion.strip() \
            or any(c in emotion for c in "\x00\r\n"):
        raise PredictionError("감정은 비어 있지 않은 문자열이어야 합니다.")
    if allowed is not None and emotion not in allowed:
        raise PredictionError("예측 감정이 지정한 라벨 목록에 없습니다.")
    confidence = fields.get("confidence")
    confidence = None if confidence is None else _score(confidence)
    review = fields.get("needs_review")
    if review is not None and type(review) is not bool:
        raise PredictionError("needs_review는 bool 또는 None이어야 합니다.")
    if review is None and threshold is not None and confidence is not None:
        review = confidence < threshold
    is_mock = fields.get("is_mock")
    if is_mock is not None and type(is_mock) is not bool:
        raise PredictionError("is_mock은 bool 또는 None이어야 합니다.")
    return {"emotion": emotion, "confidence": confidence, "needs_review": review,
            "model_id": _metadata_text(fields.get("model_id"), "model_id"),
            "is_mock": is_mock,
            "label_set_version": _metadata_text(fields.get("label_set_version"), "label_set_version")}


def analyze_rows(rows: Rows, analyzer: Analyzer, *, labels: Sequence[str] | None = None,
                 review_threshold: float | None = None, use_batch: bool = False,
                 batch_size: int = 32) -> list[dict[str, object]]:
    """Predict all rows or raise; input IDs, text, order, and extra columns survive.

    Batch mode is opt-in, requires predict_batch(list[str]), and must return
    one result per input in the same order. Echoed text is checked when present.
    A mapping without echoed text cannot independently prove correct ordering.
    """
    validate_input(rows)
    allowed = _labels(labels)
    if review_threshold is not None:
        _score(review_threshold)
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size는 양의 정수여야 합니다.")
    if type(use_batch) is not bool:
        raise ValueError("use_batch는 bool이어야 합니다.")
    if set(rows[0]).intersection(RESULT_COLUMNS):
        raise CSVValidationError("입력에 결과 컬럼이 이미 있습니다. 덮어쓰지 않습니다.")
    method = getattr(analyzer, "predict_batch" if use_batch else "predict", None)
    if not callable(method):
        raise TypeError("분석기에 요청한 predict/predict_batch 메서드가 없습니다.")
    results: list[dict[str, object]] = []
    step = batch_size if use_batch else 1
    for start in range(0, len(rows), step):
        group = rows[start:start + step]
        try:
            raw = method([row["text"] for row in group]) if use_batch else [method(group[0]["text"])]
        except Exception as exc:
            raise PredictionError(f"데이터 {start + 1}번째 행부터 모델 호출에 실패했습니다.") from exc
        if isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence) or len(raw) != len(group):
            raise PredictionError("배치 예측 개수가 입력 개수와 다르거나 반환 형식이 잘못되었습니다.")
        for offset, (row, prediction) in enumerate(zip(group, raw)):
            try:
                normalized = normalize_prediction(prediction, text=row["text"], labels=allowed,
                                                  review_threshold=review_threshold)
            except PredictionError as exc:
                raise PredictionError(f"데이터 {start + offset + 1}번째 행: {exc}") from exc
            results.append({**row, **normalized})
    return results


def validate_results(rows: Rows, *, labels: Sequence[str] | None = None) -> list[dict[str, object]]:
    """Validate saved result fields while preserving unrelated input columns."""
    validate_input(rows)
    if not set(BASE_RESULT_COLUMNS).issubset(rows[0]):
        raise PredictionError("결과에는 emotion, confidence, needs_review가 필요합니다.")
    result = []
    for row in rows:
        fields = {key: row.get(key) for key in RESULT_COLUMNS}
        result.append({**row, **normalize_prediction(fields, text=row["text"], labels=labels)})
    return result


def read_results_csv(source: Source, *, encoding: str = "utf-8-sig",
                     labels: Sequence[str] | None = None) -> list[dict[str, object]]:
    """Restore only known numeric/bool fields; blank means unavailable, not false."""
    rows = read_csv(source, encoding=encoding)
    for number, row in enumerate(rows, 1):
        if not set(BASE_RESULT_COLUMNS).issubset(row):
            raise PredictionError("결과 CSV에 필요한 컬럼이 없습니다.")
        try:
            row["confidence"] = None if row["confidence"] == "" else float(row["confidence"])
            flags = {"": None, "true": True, "false": False}
            row["needs_review"] = flags[row["needs_review"].lower()]
            row["is_mock"] = flags[row.get("is_mock", "").lower()]
            for name in ("model_id", "label_set_version"):
                row[name] = None if row.get(name, "") == "" else row[name]
        except (ValueError, KeyError) as exc:
            raise PredictionError(f"데이터 {number}번째 행: 점수 또는 bool 표시가 잘못되었습니다.") from exc
    return validate_results(rows, labels=labels)


def emotion_statistics(rows: Rows, *, labels: Sequence[str] | None = None) -> list[dict[str, object]]:
    """Count every row once. ratio is 0..1; empty data gives zero, never NaN."""
    _records(rows)
    allowed = _labels(labels)
    counts: Counter[str] = Counter()
    for row in rows:
        normalized = normalize_prediction({"emotion": row.get("emotion")}, text="", labels=allowed)
        counts[normalized["emotion"]] += 1
    order = allowed if allowed is not None else list(counts)
    return [{"emotion": name, "count": counts[name],
             "ratio": counts[name] / len(rows) if rows else 0.0} for name in order]


def summarize_results(rows: Rows, *, labels: Sequence[str] | None = None) -> dict[str, object]:
    _records(rows)
    checked = validate_results(rows, labels=labels) if rows else []
    review = {"required": 0, "not_required": 0, "unknown": 0}
    for row in checked:
        flag = row["needs_review"]
        review["unknown" if flag is None else "required" if flag else "not_required"] += 1
    return {"total": len(checked), "emotions": emotion_statistics(checked, labels=labels), "review": review}


def results_json_bytes(rows: Rows, *, labels: Sequence[str] | None = None) -> bytes:
    """Full results and descriptive statistics; None is JSON null."""
    checked = validate_results(rows, labels=labels)
    document = {"results": checked, "summary": summarize_results(checked, labels=labels)}
    return (json.dumps(document, ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode("utf-8")
