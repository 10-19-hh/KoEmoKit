"""Verify CSV/CLI integration through a trusted conversation predictor factory.

This checks data flow and the factory's reported model metadata, not accuracy
or whether an arbitrary factory really used particular model weights.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
from io import BytesIO
import json
import math
from numbers import Real
from pathlib import Path
import subprocess
import sys

from koemokit._console import configure_windows_stdio
from koemokit.batch import RESULT_COLUMNS
from koemokit.csv_io import write_bytes
from koemokit.dialogue_batch import (
    read_dialogue_results_csv, summarize_dialogue_results,
    validate_dialogue_results,
)
from koemokit.dialogue_csv import read_dialogue_csv
from koemokit.schema import EMOTION_LABELS, LABEL_SET_VERSION

ROOT = Path(__file__).resolve().parents[1]
CONFIDENCE_TOLERANCE = 1e-6


class IntegrationVerificationError(RuntimeError):
    """A controlled message safe to print without provider logs or secrets."""


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _run_cli(arguments: list[str], timeout: float) -> None:
    try:
        completed = subprocess.run(
            [sys.executable, "-m", "koemokit.csv_cli", *arguments],
            cwd=ROOT, shell=False, capture_output=True,
            encoding="utf-8", errors="replace", timeout=timeout,
        )  # Inherit the environment, including a trusted factory's PYTHONPATH.
    except (OSError, subprocess.SubprocessError) as exc:
        raise IntegrationVerificationError("CLI를 실행하지 못했거나 제한 시간을 넘었습니다.") from exc
    if completed.returncode != 0:
        # A provider may print credentials even on failure. Never echo its logs.
        raise IntegrationVerificationError("CLI 분석이 실패했습니다. 분석기 설정·모델 실행을 확인하세요.")


def _check_rows(original, results, *, allow_mock: bool):
    if not isinstance(results, list) or len(results) != len(original):
        raise IntegrationVerificationError("입력과 결과 행 수가 다릅니다.")
    try:
        checked = validate_dialogue_results(results, labels=EMOTION_LABELS)
    except (ValueError, TypeError, KeyError) as exc:
        raise IntegrationVerificationError("분석 결과가 대화·감정 결과 규격과 다릅니다.") from exc
    expected_columns = [*original[0], *RESULT_COLUMNS]
    for number, (source, row) in enumerate(zip(original, checked), 1):
        if list(row) != expected_columns or any(row.get(key) != value for key, value in source.items()):
            raise IntegrationVerificationError(f"{number}번째 결과의 원본 셀·순서·컬럼이 변경됐습니다.")
        if type(row["is_mock"]) is not bool:
            raise IntegrationVerificationError("분석 유형을 확인할 수 없습니다. is_mock이 필요합니다.")
        if row["is_mock"] and not allow_mock:
            raise IntegrationVerificationError("Mock 결과는 실제 모델 통합 검증을 통과할 수 없습니다.")
        if row["model_id"] in (None, "unspecified") or row["label_set_version"] != LABEL_SET_VERSION:
            raise IntegrationVerificationError("모델 ID 또는 라벨 버전이 확정된 규격과 다릅니다.")
        score = row["confidence"]
        if row["is_mock"] and allow_mock and score is None:
            continue
        if isinstance(score, bool) or not isinstance(score, Real) \
                or not math.isfinite(float(score)) or not 0 <= score <= 1:
            raise IntegrationVerificationError("실제 모델 결과에 유한한 0~1 예측 점수가 필요합니다.")
    metadata = {(row["model_id"], row["is_mock"], row["label_set_version"]) for row in checked}
    if len(metadata) != 1:
        raise IntegrationVerificationError("한 실행 안에서 모델 정보 또는 분석 유형이 달라졌습니다.")
    return checked


def _compare_rows(expected, actual) -> None:
    for before, after in zip(expected, actual):
        for key in before:
            left, right = before[key], after[key]
            if key == "confidence" and left is not None and right is not None:
                equal = math.isclose(left, right, rel_tol=0, abs_tol=CONFIDENCE_TOLERANCE)
            else:
                equal = left == right
            if not equal:
                raise IntegrationVerificationError("단건·배치 또는 CSV·JSON 사이의 결과가 다릅니다.")


def verify(
    input_path: Path, factory: str, output_dir: Path, *, encoding: str = "utf-8-sig",
    allow_mock: bool = False, timeout: float = 300, batch_size: int = 2,
) -> dict:
    """Save an input snapshot, run four CLI paths, then write one pass report.

    Failed runs may leave diagnostic artifacts, but never a passing report.
    Existing output paths are refused. No provider logs or environment values
    are included in the report. ``allow_mock`` is for verifier tests/demo only.
    """
    parts = factory.split(":")
    if len(parts) != 2 or not all(piece.isidentifier() for piece in parts[0].split(".")) \
            or not parts[1].isidentifier():
        raise IntegrationVerificationError("--factory에는 신뢰하는 로컬 module:function을 지정하세요.")
    if not math.isfinite(timeout) or timeout <= 0 or type(batch_size) is not int or not 1 <= batch_size <= 256:
        raise IntegrationVerificationError("제한 시간은 양수, 배치 크기는 1~256 정수여야 합니다.")
    source, destination = input_path.resolve(), output_dir.resolve()
    if destination.exists():
        raise IntegrationVerificationError("출력 폴더가 이미 있습니다. 새 경로를 지정하세요.")
    try:
        with source.open("rb") as stream:
            payload = stream.read(20 * 1024 * 1024 + 1)
        original = read_dialogue_csv(BytesIO(payload), encoding=encoding)
    except (OSError, ValueError, TypeError, LookupError) as exc:
        raise IntegrationVerificationError("입력 CSV를 읽거나 검증하지 못했습니다.") from exc
    destination.mkdir(parents=True, exist_ok=False)
    snapshot = destination / "input.csv"
    snapshot.write_bytes(payload)
    baseline = None
    artifacts = {snapshot.name: _sha256(snapshot)}
    for mode, batch in (("single", False), ("batch", True)):
        for extension in ("csv", "json"):
            target = destination / f"{mode}.{extension}"
            arguments = [
                "analyze", str(snapshot), "--input-format", "dialogue",
                "--encoding", encoding, "--factory", factory, "--output", str(target),
            ]
            if batch:
                arguments.extend(["--batch", "--batch-size", str(batch_size)])
            _run_cli(arguments, timeout)
            try:
                if extension == "csv":
                    results = read_dialogue_results_csv(target, labels=EMOTION_LABELS)
                else:
                    document = json.loads(target.read_text(encoding="utf-8"))
                    results = document["results"]
                results = _check_rows(original, results, allow_mock=allow_mock)
                if extension == "json":
                    expected_summary = summarize_dialogue_results(results)
                    if document.get("summary") != expected_summary:
                        raise IntegrationVerificationError("JSON 통계가 결과 행에서 계산한 통계와 다릅니다.")
            except IntegrationVerificationError:
                raise
            except (OSError, ValueError, TypeError, KeyError) as exc:
                raise IntegrationVerificationError("CLI 결과 파일을 읽거나 검증하지 못했습니다.") from exc
            if baseline is None:
                baseline = results
            else:
                _compare_rows(baseline, results)
            if _sha256(snapshot) != artifacts[snapshot.name]:
                raise IntegrationVerificationError("검증 도중 입력 스냅샷이 변경됐습니다.")
            artifacts[target.name] = _sha256(target)

    try:
        if any(_sha256(destination / name) != digest for name, digest in artifacts.items()):
            raise IntegrationVerificationError("검증 후 입력 또는 결과 파일이 변경됐습니다.")
    except OSError as exc:
        raise IntegrationVerificationError("검증 후 입력 또는 결과 파일을 다시 확인하지 못했습니다.") from exc

    report = {
        "status": "passed",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "reported_model_type": "mock" if baseline[0]["is_mock"] else "real",
        "allow_mock": allow_mock,
        "model_id": baseline[0]["model_id"],
        "label_set_version": baseline[0]["label_set_version"],
        "factory": factory,
        "input": {"source": str(source), "snapshot": snapshot.name,
                  "sha256": artifacts[snapshot.name], "rows": len(original), "encoding": encoding},
        "file_sha256": artifacts,
        "batch_size": batch_size,
        "confidence_tolerance": CONFIDENCE_TOLERANCE,
        "checks": ["four_cli_paths", "original_cells_and_order", "six_emotion_labels",
                   "model_metadata", "confidence_contract", "csv_round_trip",
                   "json_summary", "single_batch_csv_json_agreement", "input_snapshot_unchanged",
                   "all_artifact_hashes_unchanged"],
        "performance_evaluation": False,
        "note": "예측기 메타데이터에 근거한 데이터 연동 검사입니다. 모델 정확도·성능 평가는 아닙니다.",
    }
    report_data = (json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode("utf-8")
    write_bytes(destination / "verification_report.json", report_data)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="UI 없이 실제 대화 모델의 CSV·CLI 연동을 검증합니다.")
    parser.add_argument("--factory", required=True, help="신뢰하는 로컬 module:function. 비밀값을 넣지 마세요.")
    parser.add_argument("--input", type=Path, default=ROOT / "data/examples/sample_dialogues.csv")
    parser.add_argument("--output-dir", type=Path, required=True, help="아직 존재하지 않는 새 폴더")
    parser.add_argument("--encoding", default="utf-8-sig")
    parser.add_argument("--timeout", type=float, default=300, help="CLI 한 실행의 제한 시간(초)")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--allow-mock", action="store_true", help="검증기 테스트용. Mock은 별도로 표시합니다.")
    args = parser.parse_args(argv)
    try:
        report = verify(args.input, args.factory, args.output_dir, encoding=args.encoding,
                        allow_mock=args.allow_mock, timeout=args.timeout, batch_size=args.batch_size)
    except IntegrationVerificationError as exc:
        print(f"검증 실패: {exc}", file=sys.stderr)
        return 2
    except Exception:
        print("검증 실패: 파일 처리 또는 검증 실행에 문제가 있습니다.", file=sys.stderr)
        return 2
    kind = "Mock 테스트" if report["reported_model_type"] == "mock" else "실제 모델 표시 결과"
    print(f"{kind} CSV·CLI 연동 검증 통과: {report['input']['rows']}행, 4개 분석 경로")
    print("모델 정확도·성능 평가 결과는 아닙니다.")
    print(f"보고서: {args.output_dir.resolve() / 'verification_report.json'}")
    return 0


if __name__ == "__main__":
    configure_windows_stdio()
    raise SystemExit(main())
