"""Compare supplied web downloads with a CLI baseline, without running a model.

Artifact consistency is not proof of browser interaction, learned weights, or
classification accuracy. Keep those claims separate in a manual run record.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
from io import BytesIO
import json
import math
import os
from pathlib import Path
import sys
from typing import Any

from ._console import configure_windows_stdio
from .batch import RESULT_COLUMNS
from .csv_io import write_bytes
from .dialogue_batch import read_dialogue_results_csv, validate_dialogue_results
from .dialogue_csv import read_dialogue_csv
from .schema import EMOTION_LABELS, LABEL_SET_VERSION

SCORE_ATOL = 1e-6
MAX_FILE_BYTES = 64 * 1024 * 1024
ARTIFACT_ROLES = ("input", "cli_csv", "cli_json", "web_csv", "web_json")


class DownloadMismatch(ValueError):
    """A structural or semantic mismatch; messages never quote original cells."""


def _snapshot(path: Path) -> bytes:
    try:
        with path.open("rb") as stream:
            data = stream.read(MAX_FILE_BYTES + 1)
    except OSError:
        raise DownloadMismatch("입력 또는 결과 파일을 읽을 수 없습니다.") from None
    if len(data) > MAX_FILE_BYTES:
        raise DownloadMismatch("비교 파일의 크기 제한(64 MiB)을 초과했습니다.")
    return data


def _unique_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise DownloadMismatch("JSON에 중복된 키가 있습니다.")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise DownloadMismatch("JSON에 유한하지 않은 숫자가 있습니다.")


def _json_document(data: bytes) -> dict[str, Any]:
    try:
        doc = json.loads(data.decode("utf-8-sig"), object_pairs_hook=_unique_pairs,
                         parse_constant=_reject_constant)
    except (UnicodeError, ValueError, RecursionError):
        raise DownloadMismatch("결과 JSON 형식이 올바르지 않습니다.") from None
    if not isinstance(doc, dict) or set(doc) != {"results", "summary"}:
        raise DownloadMismatch("JSON에는 results와 summary가 필요합니다.")
    return doc


def _check_summary(summary: object, rows: list[dict[str, Any]]) -> None:
    """Allow omitted zero-count labels and arbitrary distribution ordering."""
    if not isinstance(summary, dict) or set(summary) != {"total", "emotions", "review"}:
        raise DownloadMismatch("JSON 통계 항목이 올바르지 않습니다.")
    if type(summary["total"]) is not int or summary["total"] != len(rows):
        raise DownloadMismatch("JSON 통계의 전체 개수가 결과 행 수와 다릅니다.")
    expected_review = {"required": 0, "not_required": 0, "unknown": 0}
    for row in rows:
        flag = row["needs_review"]
        key = "unknown" if flag is None else "required" if flag else "not_required"
        expected_review[key] += 1
    review = summary["review"]
    if not isinstance(review, dict) or set(review) != set(expected_review) or any(
        type(review[k]) is not int or review[k] != n for k, n in expected_review.items()
    ):
        raise DownloadMismatch("JSON 검토 상태 통계가 결과와 다릅니다.")
    entries = summary["emotions"]
    if not isinstance(entries, list):
        raise DownloadMismatch("JSON 감정 분포는 목록이어야 합니다.")
    counts = Counter(row["emotion"] for row in rows)
    seen: set[str] = set()
    for entry in entries:
        if not isinstance(entry, dict) or set(entry) != {"emotion", "count", "ratio"}:
            raise DownloadMismatch("JSON 감정 분포 항목이 올바르지 않습니다.")
        label, count, ratio = entry["emotion"], entry["count"], entry["ratio"]
        if not isinstance(label, str) or label not in EMOTION_LABELS or label in seen:
            raise DownloadMismatch("JSON 감정 이름이 잘못되었거나 중복됐습니다.")
        seen.add(label)
        if type(count) is not int or count != counts[label]:
            raise DownloadMismatch("JSON 감정별 개수가 결과와 다릅니다.")
        if type(ratio) not in (int, float) or not math.isfinite(ratio) or not math.isclose(
            ratio, count / len(rows), rel_tol=0, abs_tol=1e-12
        ):
            raise DownloadMismatch("JSON 감정별 비율이 결과와 다릅니다.")
    if not set(counts).issubset(seen):
        raise DownloadMismatch("JSON 통계에서 결과에 존재하는 감정이 누락됐습니다.")


def _read_results(data: bytes, role: str, original: list[dict[str, str]],
                  allow_mock: bool) -> list[dict[str, Any]]:
    expected_columns = list(original[0]) + list(RESULT_COLUMNS)
    document = None
    try:
        if role.endswith("json"):
            document = _json_document(data)
            raw = document["results"]
        else:
            raw = read_dialogue_csv(BytesIO(data), max_bytes=MAX_FILE_BYTES)
        if not isinstance(raw, list) or len(raw) != len(original):
            raise DownloadMismatch("입력과 결과의 행 수가 다릅니다.")
        for i, (source, result) in enumerate(zip(original, raw), 1):
            if not isinstance(result, dict) or set(result) != set(expected_columns):
                raise DownloadMismatch(f"{i}번째 결과 행의 컬럼이 다릅니다.")
            if role.endswith("csv") and list(result) != expected_columns:
                raise DownloadMismatch("결과 CSV의 컬럼 순서가 다릅니다.")
            if any(type(result[k]) is not str or result[k] != value for k, value in source.items()):
                raise DownloadMismatch(f"{i}번째 결과 행의 원문·ID·순서·추가 컬럼이 다릅니다.")
        if document is None:
            # Parse types from the already checked snapshot, not a mutable path.
            rows = read_dialogue_results_csv(
                BytesIO(data), labels=EMOTION_LABELS, max_bytes=MAX_FILE_BYTES,
            )
        else:
            rows = validate_dialogue_results(raw, labels=EMOTION_LABELS)
        for row in rows:
            if row["label_set_version"] != LABEL_SET_VERSION:
                raise DownloadMismatch("결과의 라벨 버전이 현재 규격과 다릅니다.")
            if row["model_id"] in (None, "unspecified") or row["is_mock"] is None:
                raise DownloadMismatch("결과의 모델 정보가 확인되지 않습니다.")
            if not allow_mock and (row["is_mock"] is not False or row["confidence"] is None):
                raise DownloadMismatch("기본 검증은 실제 분석 표시와 점수를 요구합니다. Mock은 별도 옵션이 필요합니다.")
        if len({row["model_id"] for row in rows}) != 1 or len({row["is_mock"] for row in rows}) != 1:
            raise DownloadMismatch("한 파일에 서로 다른 모델 또는 분석 유형이 섞여 있습니다.")
        if document is not None:
            _check_summary(document["summary"], rows)
    except DownloadMismatch as exc:
        raise DownloadMismatch(f"{role}: {exc}") from None
    except (TypeError, ValueError, LookupError, OverflowError):
        # Do not forward parser errors containing user-provided column names.
        raise DownloadMismatch(f"{role}: 결과 자료형 또는 CSV/JSON 규격이 올바르지 않습니다.") from None
    return rows


def _compare(reference: list[dict[str, Any]], candidate: list[dict[str, Any]], role: str) -> None:
    for i, (left, right) in enumerate(zip(reference, candidate), 1):
        for key in RESULT_COLUMNS:
            a, b = left[key], right[key]
            if key == "confidence" and a is not None and b is not None:
                same = math.isclose(a, b, rel_tol=0, abs_tol=SCORE_ATOL)
            else:
                same = type(a) is type(b) and a == b
            if not same:
                raise DownloadMismatch(f"{role}: {i}번째 행의 {key}가 CLI 기준과 다릅니다.")


def verify_downloads(
    input_csv: str | os.PathLike[str], cli_csv: str | os.PathLike[str],
    cli_json: str | os.PathLike[str], web_csv: str | os.PathLike[str],
    web_json: str | os.PathLike[str], *, input_encoding: str = "utf-8-sig",
    allow_mock: bool = False,
) -> dict[str, Any]:
    """Check five supplied files; return no raw dialogue, IDs, or local paths.

    Requires matching metadata and unrounded score tolerance 1e-6. The report
    describes supplied artifacts only, not how they were generated. A caller
    must independently record browser operation and model provenance.
    """
    if type(allow_mock) is not bool:
        raise ValueError("allow_mock는 bool이어야 합니다.")
    paths = dict(zip(ARTIFACT_ROLES, map(Path, (input_csv, cli_csv, cli_json, web_csv, web_json))))
    snapshots = {role: _snapshot(path) for role, path in paths.items()}
    try:
        ordered_paths = list(paths.values())
        if any(os.path.samefile(a, b) for i, a in enumerate(ordered_paths) for b in ordered_paths[i+1:]):
            raise DownloadMismatch("각 입력·결과에는 서로 다른 파일을 지정해야 합니다.")
        original = read_dialogue_csv(BytesIO(snapshots["input"]), encoding=input_encoding)
        if set(original[0]).intersection(RESULT_COLUMNS):
            raise DownloadMismatch("원본 입력에 결과 컬럼이 이미 있습니다.")
    except DownloadMismatch:
        raise
    except (TypeError, ValueError, OSError, LookupError):
        raise DownloadMismatch("원본 입력 파일 또는 파일 경로 규격을 확인하세요.") from None
    results = {role: _read_results(snapshots[role], role, original, allow_mock)
               for role in ARTIFACT_ROLES[1:]}
    for role in ARTIFACT_ROLES[2:]:
        _compare(results["cli_csv"], results[role], role)
    hashes = {role: hashlib.sha256(data).hexdigest() for role, data in snapshots.items()}
    for role, path in paths.items():
        if hashlib.sha256(_snapshot(path)).hexdigest() != hashes[role]:
            raise DownloadMismatch("비교 도중 입력 또는 결과 파일이 변경됐습니다.")
    return {
        "schema_version": "koemokit-download-check-v1", "status": "passed",
        "scope": "supplied_artifact_consistency", "rows": len(original),
        "allow_mock": allow_mock,
        "reported_model_type": "mock" if results["cli_csv"][0]["is_mock"] else "real",
        "score_absolute_tolerance": SCORE_ATOL, "sha256": hashes,
        "browser_actions_verified": False, "model_weights_verified": False,
        "performance_evaluation": False,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="대화 CSV: 웹 다운로드와 CLI 결과 파일 대조")
    for name in ("input", "cli-csv", "cli-json", "web-csv", "web-json", "report"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--input-encoding", default="utf-8-sig")
    parser.add_argument("--allow-mock", action="store_true", help="Mock 검증임을 보고서에 명시")
    args = parser.parse_args(argv)
    try:
        if args.report.exists() or args.report.is_symlink():
            raise DownloadMismatch("보고서 경로가 이미 존재합니다. 새 경로를 지정하세요.")
        result = verify_downloads(args.input, args.cli_csv, args.cli_json, args.web_csv,
                                  args.web_json, input_encoding=args.input_encoding,
                                  allow_mock=args.allow_mock)
        write_bytes(args.report, (json.dumps(result, ensure_ascii=False, allow_nan=False,
                                            indent=2) + "\n").encode("utf-8"))
        print(f"파일 대조 통과: {result['rows']}행 / {result['reported_model_type']} 표시 결과")
        print("파일 내용의 일치만 확인했습니다. 실제 모델 실행·브라우저 조작 증거는 별도로 기록하세요.")
        return 0
    except DownloadMismatch as exc:
        print(f"검증 실패: {exc}", file=sys.stderr)
    except (OSError, TypeError, ValueError):
        print("검증 실패: 파일 읽기·저장 또는 옵션을 확인하세요.", file=sys.stderr)
    return 2


if __name__ == "__main__":
    configure_windows_stdio()
    raise SystemExit(main())
