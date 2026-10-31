"""Classification metrics and error distribution for taxonomy-v2 predictions.

Pure Python, no extra dependencies. Reports contain aggregate counts only:
no utterances, record identifiers, row numbers, or per-record values.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re
import statistics

from .schema import EMOTION_LABELS, LABEL_SET_VERSION

REPORT_SCHEMA_VERSION = "koemokit-evaluation-metrics-v1"
PURPOSES = ("historical_replay", "independent_test")
MAX_PREDICTION_BYTES = 256 * 1024 * 1024
# Descriptive bins only. They are not calibrated thresholds and are not tuned here.
CONFIDENCE_BINS = ((0.0, 0.5), (0.5, 0.65), (0.65, 0.8), (0.8, 0.9), (0.9, 1.0))
HIGH_CONFIDENCE = 0.9
_HEX = re.compile(r"[0-9a-f]{64}")
_DATASET_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")


class EvaluationMetricError(ValueError):
    """Value-safe error: never include record values, labels from input, or paths."""


def _check_labels(labels: Sequence[str]) -> tuple[str, ...]:
    if not isinstance(labels, Sequence) or isinstance(labels, (str, bytes, bytearray)) \
            or not all(isinstance(label, str) for label in labels) \
            or tuple(labels) != tuple(EMOTION_LABELS):
        raise EvaluationMetricError("Label order must be the fixed taxonomy-v2 order")
    return tuple(EMOTION_LABELS)


def _check_dataset_id(value: str | None) -> str | None:
    # Older prediction files may omit this optional identifier. Never normalize
    # arbitrary metadata into a report: paths and free-form text are rejected.
    if value is not None and (not isinstance(value, str) or not _DATASET_ID.fullmatch(value)):
        raise EvaluationMetricError("Dataset ID must be a short opaque identifier or null")
    return value


def _check_pairs(y_true: Sequence[str], y_pred: Sequence[str], labels: tuple[str, ...]) -> None:
    if isinstance(y_true, (str, bytes)) or isinstance(y_pred, (str, bytes)):
        raise EvaluationMetricError("Gold and predicted labels must be sequences")
    if len(y_true) != len(y_pred):
        raise EvaluationMetricError("Gold and predicted label counts differ")
    if not y_true:
        raise EvaluationMetricError("At least one evaluated record is required")
    allowed = set(labels)
    for position, (gold, pred) in enumerate(zip(y_true, y_pred), 1):
        if gold not in allowed:
            # Empty gold (hurt/neutral examples) and excluded labels never enter metrics.
            raise EvaluationMetricError(f"Gold label at position {position} is outside the fixed label set")
        if pred not in allowed:
            raise EvaluationMetricError(f"Predicted label at position {position} is outside the fixed label set")


def confusion_matrix(y_true: Sequence[str], y_pred: Sequence[str],
                     labels: Sequence[str] = EMOTION_LABELS) -> list[list[int]]:
    """Rows are gold labels and columns are predictions, both in fixed order."""
    order = _check_labels(labels)
    _check_pairs(y_true, y_pred, order)
    index = {label: i for i, label in enumerate(order)}
    matrix = [[0] * len(order) for _ in order]
    for gold, pred in zip(y_true, y_pred):
        matrix[index[gold]][index[pred]] += 1
    return matrix


def classification_metrics(y_true: Sequence[str], y_pred: Sequence[str],
                           labels: Sequence[str] = EMOTION_LABELS) -> dict:
    """Accuracy, macro and per-label precision/recall/F1, and the confusion matrix.

    Undefined ratios (no predictions or no gold records for a label) are 0.0,
    matching scikit-learn's zero_division=0, and are listed in undefined_metrics.
    Macro averages always use all six labels.
    """
    order = _check_labels(labels)
    matrix = confusion_matrix(y_true, y_pred, order)
    total = len(y_true)
    correct = sum(matrix[i][i] for i in range(len(order)))
    per_label = {}
    undefined = []
    for i, label in enumerate(order):
        tp = matrix[i][i]
        support = sum(matrix[i])
        predicted = sum(row[i] for row in matrix)
        fp, fn = predicted - tp, support - tp
        if predicted == 0:
            undefined.append({"label": label, "metric": "precision"})
        if support == 0:
            undefined.append({"label": label, "metric": "recall"})
        if 2 * tp + fp + fn == 0:
            undefined.append({"label": label, "metric": "f1"})
        per_label[label] = {
            "precision": tp / predicted if predicted else 0.0,
            "recall": tp / support if support else 0.0,
            "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
            "support": support, "predicted": predicted, "true_positive": tp,
        }
    n = len(order)
    return {
        "labels": list(order), "total": total, "correct": correct,
        "accuracy": correct / total,
        "macro_precision": sum(v["precision"] for v in per_label.values()) / n,
        "macro_recall": sum(v["recall"] for v in per_label.values()) / n,
        "macro_f1": sum(v["f1"] for v in per_label.values()) / n,
        "per_label": per_label,
        "confusion_matrix": {"rows": "gold", "columns": "predicted", "matrix": matrix},
        "undefined_metrics": undefined,
        "zero_division": 0.0,
    }


def _check_confidence(confidence: Sequence[float], total: int) -> None:
    if isinstance(confidence, (str, bytes)) or len(confidence) != total:
        raise EvaluationMetricError("Confidence count differs from the label count")
    for position, value in enumerate(confidence, 1):
        if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1:
            raise EvaluationMetricError(f"Confidence at position {position} must be a finite 0-1 number")


def _summary(values: list[float]) -> dict:
    if not values:
        return {"count": 0, "mean": None, "median": None}
    return {"count": len(values), "mean": statistics.fmean(values), "median": statistics.median(values)}


def error_analysis(y_true: Sequence[str], y_pred: Sequence[str],
                   confidence: Sequence[float] | None = None,
                   labels: Sequence[str] = EMOTION_LABELS) -> dict:
    """Aggregate error distribution: confused pairs, per-label errors, confidence bins."""
    order = _check_labels(labels)
    matrix = confusion_matrix(y_true, y_pred, order)
    total = len(y_true)
    errors = total - sum(matrix[i][i] for i in range(len(order)))
    pairs = []
    for i, gold in enumerate(order):
        support = sum(matrix[i])
        for j, pred in enumerate(order):
            if i != j and matrix[i][j]:
                pairs.append({"gold": gold, "predicted": pred, "count": matrix[i][j],
                              "share_of_gold_label": matrix[i][j] / support,
                              "share_of_errors": matrix[i][j] / errors})
    pairs.sort(key=lambda p: (-p["count"], order.index(p["gold"]), order.index(p["predicted"])))
    per_label = {}
    for i, gold in enumerate(order):
        support = sum(matrix[i])
        wrong = support - matrix[i][i]
        top = max((j for j in range(len(order)) if j != i), key=lambda j: (matrix[i][j], -j))
        per_label[gold] = {"support": support, "errors": wrong,
                           "error_rate": wrong / support if support else None,
                           "most_common_wrong_prediction": order[top] if matrix[i][top] else None}
    result = {"total": total, "errors": errors, "error_rate": errors / total,
              "confused_pairs": pairs, "per_gold_label": per_label}
    if confidence is not None:
        _check_confidence(confidence, total)
        hits = [gold == pred for gold, pred in zip(y_true, y_pred)]
        bins = []
        for low, high in CONFIDENCE_BINS:
            inside = [hit for hit, value in zip(hits, confidence)
                      if low <= value < high or (high == 1.0 and value == 1.0)]
            bins.append({"range": [low, high], "count": len(inside), "correct": sum(inside),
                         "accuracy": sum(inside) / len(inside) if inside else None})
        result["confidence"] = {
            "note": "top-1 softmax; not calibrated accuracy; bins are descriptive, not tuned thresholds",
            "correct": _summary([v for hit, v in zip(hits, confidence) if hit]),
            "incorrect": _summary([v for hit, v in zip(hits, confidence) if not hit]),
            "bins": bins,
            "high_confidence_threshold": HIGH_CONFIDENCE,
            "high_confidence_errors": sum(1 for hit, v in zip(hits, confidence)
                                          if not hit and v >= HIGH_CONFIDENCE),
        }
    return result


@dataclass(frozen=True)
class PredictionSet:
    purpose: str
    dataset_id: str | None
    file_sha256: str
    labels: tuple[str, ...]
    y_true: tuple[str, ...]
    y_pred: tuple[str, ...]
    confidence: tuple[float, ...]
    independence_verified: bool
    formal_performance_claim: bool

    @property
    def rows(self) -> int:
        return len(self.y_true)


def load_prediction_file(path: str | Path, *, expected_sha256: str) -> PredictionSet:
    """Read a supplied prediction JSON read-only and validate its contract.

    The file is never modified. The SHA-256 must match before any field is used.
    """
    if not isinstance(expected_sha256, str) or not _HEX.fullmatch(expected_sha256):
        raise EvaluationMetricError("Expected SHA-256 must be 64 lowercase hex characters")
    try:
        with Path(path).open("rb") as stream:
            data = stream.read(MAX_PREDICTION_BYTES + 1)
    except OSError as exc:
        raise EvaluationMetricError("The prediction file could not be read") from exc
    if len(data) > MAX_PREDICTION_BYTES:
        raise EvaluationMetricError("The prediction file exceeds the size limit")
    digest = hashlib.sha256(data).hexdigest()
    if digest != expected_sha256:
        raise EvaluationMetricError("Prediction file SHA-256 does not match the expected value")
    try:
        payload = json.loads(data.decode("utf-8-sig"))
    except (UnicodeError, ValueError) as exc:
        raise EvaluationMetricError("The prediction file is not valid UTF-8 JSON") from exc
    if not isinstance(payload, dict) or payload.get("purpose") not in PURPOSES:
        raise EvaluationMetricError("Unsupported prediction file purpose")
    labels = _check_labels(payload.get("label_order"))
    dataset_id = _check_dataset_id(payload.get("dataset_id"))
    rows = payload.get("predictions")
    if not isinstance(rows, list) or not rows or type(payload.get("rows")) is not int \
            or payload["rows"] != len(rows):
        raise EvaluationMetricError("Prediction row count is missing or inconsistent")
    for flag in ("independence_verified", "formal_performance_claim"):
        if type(payload.get(flag)) is not bool:
            raise EvaluationMetricError("Prediction scope flags must be booleans")
    index = {label: i for i, label in enumerate(labels)}
    y_true, y_pred, confidence = [], [], []
    for position, row in enumerate(rows, 1):
        try:
            gold, pred, score = row["label_true"], row["label_pred"], row["confidence"]
            if gold not in index or pred not in index \
                    or type(row["label_true_id"]) is not int or row["label_true_id"] != index[gold] \
                    or type(row["label_pred_id"]) is not int or row["label_pred_id"] != index[pred] \
                    or row["is_mock"] is not False or row["label_set_version"] != LABEL_SET_VERSION \
                    or type(score) not in (int, float) or not math.isfinite(score) or not 0 <= score <= 1:
                raise EvaluationMetricError("invalid")
        except (TypeError, KeyError, EvaluationMetricError) as exc:
            raise EvaluationMetricError(f"Prediction row {position} violates the contract") from exc
        y_true.append(gold)
        y_pred.append(pred)
        confidence.append(float(score))
    return PredictionSet(
        payload["purpose"], dataset_id, digest, labels,
        tuple(y_true), tuple(y_pred), tuple(confidence),
        payload["independence_verified"], payload["formal_performance_claim"],
    )


def evaluation_report(predictions: PredictionSet) -> dict:
    """Aggregate-only report that keeps the source purpose and scope flags."""
    dataset_id = _check_dataset_id(predictions.dataset_id)
    scope = ("historical_replay: 기존 internal Test의 예측 재현 결과이며 새 독립 시험 성능이 아닙니다."
             if predictions.purpose == "historical_replay"
             else "independent_test: 제출된 사용 이력 아래의 결과이며 독립성 증명이 아닙니다.")
    return {
        "schema_version": REPORT_SCHEMA_VERSION,
        "purpose": predictions.purpose,
        "scope_note": scope,
        "dataset_id": dataset_id,
        "prediction_file_sha256": predictions.file_sha256,
        "label_set_version": LABEL_SET_VERSION,
        "rows": predictions.rows,
        "metrics": classification_metrics(predictions.y_true, predictions.y_pred, predictions.labels),
        "error_analysis": error_analysis(predictions.y_true, predictions.y_pred,
                                         predictions.confidence, predictions.labels),
        "independence_verified": predictions.independence_verified,
        "formal_performance_claim": False,
        "contains_text_or_record_identifiers": False,
    }


def _pct(value) -> str:
    return "-" if value is None else f"{value * 100:.2f}%"


def _num(value) -> str:
    return "-" if value is None else f"{value:.4f}"


def render_markdown(report: dict) -> str:
    """Human-readable summary of an evaluation_report (aggregates only)."""
    metrics, errors = report["metrics"], report["error_analysis"]
    labels = metrics["labels"]
    lines = [
        f"# 평가 결과 — {report['purpose']}", "",
        f"> {report['scope_note']}", "",
        f"- 행 수: {report['rows']:,}",
        f"- 예측 파일 SHA-256: `{report['prediction_file_sha256']}`",
        f"- 라벨 버전: `{report['label_set_version']}`",
        f"- independence_verified: `{str(report['independence_verified']).lower()}`, "
        f"formal_performance_claim: `false`", "",
        "## 전체 지표", "",
        "| 지표 | 값 |", "| --- | --- |",
        f"| Accuracy | {_num(metrics['accuracy'])} ({metrics['correct']:,}/{metrics['total']:,}) |",
        f"| Macro-F1 | {_num(metrics['macro_f1'])} |",
        f"| Macro Precision | {_num(metrics['macro_precision'])} |",
        f"| Macro Recall | {_num(metrics['macro_recall'])} |", "",
        "## 라벨별 지표", "",
        "| 라벨 | Precision | Recall | F1 | 정답 수 | 예측 수 |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for label in labels:
        v = metrics["per_label"][label]
        lines.append(f"| {label} | {_num(v['precision'])} | {_num(v['recall'])} | {_num(v['f1'])} "
                     f"| {v['support']:,} | {v['predicted']:,} |")
    if metrics["undefined_metrics"]:
        listed = ", ".join(f"{u['label']} {u['metric']}" for u in metrics["undefined_metrics"])
        lines += ["", f"정의되지 않아 0으로 처리한 값: {listed}"]
    lines += ["", "## Confusion Matrix (행: 정답, 열: 예측)", "",
              "| 정답 \\ 예측 | " + " | ".join(labels) + " | 합계 |",
              "| --- | " + " | ".join("---" for _ in labels) + " | --- |"]
    for label, row in zip(labels, metrics["confusion_matrix"]["matrix"]):
        lines.append(f"| {label} | " + " | ".join(f"{n:,}" for n in row) + f" | {sum(row):,} |")
    lines += ["", "## 오류 분포", "",
              f"- 전체 오류: {errors['errors']:,}건 ({_pct(errors['error_rate'])})", "",
              "### 자주 혼동하는 라벨 (상위 10)", "",
              "| 순위 | 정답 → 예측 | 건수 | 해당 정답 중 비율 | 전체 오류 중 비율 |",
              "| --- | --- | --- | --- | --- |"]
    for rank, pair in enumerate(errors["confused_pairs"][:10], 1):
        lines.append(f"| {rank} | {pair['gold']} → {pair['predicted']} | {pair['count']:,} "
                     f"| {_pct(pair['share_of_gold_label'])} | {_pct(pair['share_of_errors'])} |")
    lines += ["", "### 정답 라벨별 오류", "",
              "| 정답 라벨 | 정답 수 | 오류 | 오류율 | 가장 많이 틀린 예측 |", "| --- | --- | --- | --- | --- |"]
    for label in labels:
        v = errors["per_gold_label"][label]
        lines.append(f"| {label} | {v['support']:,} | {v['errors']:,} | {_pct(v['error_rate'])} "
                     f"| {v['most_common_wrong_prediction'] or '-'} |")
    if "confidence" in errors:
        conf = errors["confidence"]
        lines += ["", "### 점수(confidence) 분포", "",
                  "> top-1 softmax 점수이며 보정된 정확도가 아닙니다. 구간은 설명용이며 임계값을 조정하지 않았습니다.", "",
                  "| 구분 | 건수 | 평균 | 중앙값 |", "| --- | --- | --- | --- |",
                  f"| 정답 | {conf['correct']['count']:,} | {_num(conf['correct']['mean'])} | {_num(conf['correct']['median'])} |",
                  f"| 오답 | {conf['incorrect']['count']:,} | {_num(conf['incorrect']['mean'])} | {_num(conf['incorrect']['median'])} |",
                  "", "| 점수 구간 | 건수 | 정답 | 구간 정확도 |", "| --- | --- | --- | --- |"]
        for b in conf["bins"]:
            low, high = b["range"]
            closing = "]" if high == 1.0 else ")"
            lines.append(f"| [{low:.2f}, {high:.2f}{closing} | {b['count']:,} | {b['correct']:,} | {_pct(b['accuracy'])} |")
        lines += ["", f"- 점수 {conf['high_confidence_threshold']} 이상인데 틀린 예측: "
                      f"{conf['high_confidence_errors']:,}건"]
    return "\n".join(lines) + "\n"
