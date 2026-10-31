"""Create a blind labeling sheet from the public example dialogues.

Removes label/type/rationale and shuffles rows with a fixed seed so the
grouped order of the source file does not reveal answers. IDs are kept so
the second labeler's answers can be compared later. Never overwrites.

Example:
    python -X utf8 examples/make_blind_labeling_sheet.py ^
        --input data/examples/eval_dialogues.csv ^
        --output evaluation_runs/blind_labeling_sheet.csv
"""
from __future__ import annotations

import argparse
import csv
import io
from pathlib import Path
import random
import sys

KEEP = ("id", "hs01", "hs02", "hs03")
HIDDEN = ("label", "type", "rationale")


def blind_rows(text: str, seed: int) -> list[dict]:
    reader = csv.DictReader(io.StringIO(text))
    if reader.fieldnames is None or not set(KEEP) <= set(reader.fieldnames):
        raise ValueError("Input must contain id, hs01, hs02, hs03 columns")
    rows = [{key: row[key] or "" for key in KEEP} for row in reader]
    if not rows or len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Input rows are empty or IDs are duplicated")
    random.Random(seed).shuffle(rows)
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=20261030)
    args = parser.parse_args(argv)
    if args.output.exists() or not args.output.parent.is_dir():
        print("오류: 출력 파일이 이미 있거나 출력 폴더가 없습니다.", file=sys.stderr)
        return 2
    try:
        rows = blind_rows(args.input.read_text(encoding="utf-8-sig"), args.seed)
        with args.output.open("x", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=[*KEEP, "label"])
            writer.writeheader()
            for row in rows:
                writer.writerow({**row, "label": ""})
    except (OSError, UnicodeError, ValueError) as exc:
        print(f"오류: {exc}", file=sys.stderr)
        return 2
    print(f"blind sheet rows={len(rows)} (label/type/rationale removed, order shuffled)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
