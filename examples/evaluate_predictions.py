"""Compute aggregate metrics from a supplied prediction JSON (read-only).

Example:
    python -X utf8 examples/evaluate_predictions.py ^
        --predictions C:\\private\\historical_predictions.json ^
        --expected-sha256 <sha256 from the handoff README> ^
        --output evaluation_runs/historical_metrics.json ^
        --markdown evaluation_runs/historical_metrics.md

Outputs are aggregate only and are never overwritten. Exit code 2 on any failure.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from koemokit.eval_metrics import (
    EvaluationMetricError, evaluation_report, load_prediction_file, render_markdown,
)


def _write_new(path: Path, text: str) -> None:
    # "x" refuses to replace an existing result; the parent folder must already exist.
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(text)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--expected-sha256", required=True)
    parser.add_argument("--output", required=True, type=Path, help="new JSON report path")
    parser.add_argument("--markdown", type=Path, help="optional new Markdown summary path")
    args = parser.parse_args(argv)

    targets = [p for p in (args.output, args.markdown) if p is not None]
    if len({p.resolve() for p in targets}) != len(targets):
        print("오류: 출력 경로가 서로 같습니다.", file=sys.stderr)
        return 2
    for target in targets:
        if target.exists():
            print("오류: 출력 파일이 이미 있습니다. 새 파일 이름을 사용하세요.", file=sys.stderr)
            return 2
        if not target.parent.is_dir():
            print("오류: 출력 폴더가 없습니다. 먼저 만들어 주세요.", file=sys.stderr)
            return 2
    try:
        report = evaluation_report(load_prediction_file(args.predictions, expected_sha256=args.expected_sha256))
    except EvaluationMetricError as exc:
        print(f"오류: {exc}", file=sys.stderr)
        return 2
    try:
        _write_new(args.output, json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        if args.markdown is not None:
            _write_new(args.markdown, render_markdown(report))
    except OSError:
        print("오류: 결과 파일을 저장하지 못했습니다.", file=sys.stderr)
        return 2
    metrics = report["metrics"]
    print(f"[{report['purpose']}] rows={report['rows']} "
          f"accuracy={metrics['accuracy']:.4f} macro_f1={metrics['macro_f1']:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
