"""CSV파트 CLI. No default model, silent mock, or implicit review threshold."""
from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
from pathlib import Path

from ._console import configure_windows_stdio
from .batch import analyze_rows, read_results_csv, results_json_bytes, summarize_results
from .csv_io import read_csv, write_bytes, write_csv
from .dialogue_csv import read_dialogue_csv
from .dialogue_batch import (
    analyze_dialogue_rows, dialogue_results_json_bytes,
    read_dialogue_results_csv, summarize_dialogue_results,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="KoEmoKit CSV 입력 검증·분석·통계")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("validate", "analyze", "summarize"):
        command = commands.add_parser(name)
        command.add_argument("input", type=Path)
        command.add_argument("--encoding", default="utf-8-sig")
        command.add_argument("--input-format", choices=("text", "dialogue"), default="text",
                             help="text: id,text / dialogue: id,hs01,hs02 및 선택 hs03")
        if name == "analyze":
            command.add_argument("--factory", required=True, help="신뢰하는 로컬 module:create_analyzer")
            command.add_argument("--output", required=True, type=Path)
            command.add_argument("--overwrite", action="store_true")
            command.add_argument("--batch", action="store_true")
            command.add_argument("--batch-size", type=int, default=32)
            command.add_argument("--review-threshold", type=float, default=None)
    args = parser.parse_args(argv)
    try:
        if args.command == "validate":
            if args.input_format == "dialogue":
                rows = read_dialogue_csv(args.input, encoding=args.encoding)
                print(f"대화 CSV 검증 완료: {len(rows)}행")
            else:
                rows = read_csv(args.input, encoding=args.encoding)
                print(f"CSV 검증 완료: {len(rows)}행")
            return 0
        if args.command == "summarize":
            if args.input_format == "dialogue":
                summary = summarize_dialogue_results(
                    read_dialogue_results_csv(args.input, encoding=args.encoding))
            else:
                summary = summarize_results(read_results_csv(args.input, encoding=args.encoding))
            print(json.dumps(summary, ensure_ascii=False, allow_nan=False, indent=2))
            return 0
        if args.input.resolve() == args.output.resolve() or (
            args.output.exists() and os.path.samefile(args.input, args.output)
        ):
            raise ValueError("입력 파일을 결과 파일로 덮어쓸 수 없습니다.")
        if args.output.suffix.lower() not in (".csv", ".json"):
            raise ValueError("출력 확장자는 .csv 또는 .json이어야 합니다.")
        if args.output.exists() and not args.overwrite:
            raise FileExistsError("출력 파일이 이미 있습니다. 다른 경로를 사용하세요.")
        reader = read_dialogue_csv if args.input_format == "dialogue" else read_csv
        rows = reader(args.input, encoding=args.encoding)
        module, separator, factory_name = args.factory.partition(":")
        if not separator or not module or not factory_name:
            raise ValueError("--factory는 module:function 형식이어야 합니다.")
        try:
            factory = getattr(importlib.import_module(module), factory_name)
            analyzer = factory()
        except Exception as exc:
            raise ValueError("분석기 생성에 실패했습니다. --factory 설정을 확인하세요.") from exc
        analyze = analyze_dialogue_rows if args.input_format == "dialogue" else analyze_rows
        results = analyze(rows, analyzer, use_batch=args.batch, batch_size=args.batch_size,
                          review_threshold=args.review_threshold)
        if args.output.suffix.lower() == ".csv":
            write_csv(args.output, results, overwrite=args.overwrite)
        else:
            serialize_json = (dialogue_results_json_bytes if args.input_format == "dialogue"
                              else results_json_bytes)
            write_bytes(args.output, serialize_json(results), overwrite=args.overwrite)
        prefix = "대화 CSV" if args.input_format == "dialogue" else "CSV"
        print(f"{prefix} 분석 완료: {len(results)}행 → {args.output}")
        return 0
    except (ValueError, TypeError, OSError, LookupError) as exc:
        print(f"오류: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    configure_windows_stdio()
    raise SystemExit(main())
