"""Create a blind labeling sheet and a separate ID key from the public examples.

The sheet for the second labeler drops label/type/rationale AND the original
IDs: original IDs are grouped by emotion, so sorting by them would restore
the answer order. Each row gets a new random ID (B01, B02, ...) assigned after
an unpredictable shuffle. The new-ID -> original-ID key is written to a
separate file that must NOT be given to the labeler. The source file is only
read. Neither output is ever overwritten.

Example:
    python -X utf8 examples/make_blind_labeling_sheet.py ^
        --input data/examples/eval_dialogues.csv ^
        --output evaluation_runs/blind_labeling_sheet.csv ^
        --key evaluation_runs/blind_labeling_key.csv
"""
from __future__ import annotations

import argparse
import csv
import io
from pathlib import Path
import random
import sys

TEXT_COLUMNS = ("hs01", "hs02", "hs03")
SHEET_COLUMNS = ("blind_id", *TEXT_COLUMNS, "label")
KEY_COLUMNS = ("blind_id", "source_id")


def blind_rows(text: str, rng: random.Random | None = None) -> tuple[list[dict], list[dict]]:
    """Return (sheet rows, key rows). The default RNG is OS-random, not seeded,
    so the order cannot be regenerated from the public source file."""
    reader = csv.DictReader(io.StringIO(text))
    if reader.fieldnames is None or not {"id", *TEXT_COLUMNS} <= set(reader.fieldnames):
        raise ValueError("Input must contain id, hs01, hs02, hs03 columns")
    rows = list(reader)
    ids = [row["id"] for row in rows]
    if not rows or any(not i for i in ids) or len(set(ids)) != len(ids):
        raise ValueError("Input rows are empty or IDs are missing or duplicated")
    order = list(range(len(rows)))
    (rng or random.SystemRandom()).shuffle(order)
    width = max(2, len(str(len(rows))))
    sheet, key = [], []
    for n, index in enumerate(order, start=1):
        blind_id = f"B{n:0{width}d}"
        source = rows[index]
        sheet.append({"blind_id": blind_id, **{c: source[c] or "" for c in TEXT_COLUMNS}, "label": ""})
        key.append({"blind_id": blind_id, "source_id": source["id"]})
    return sheet, key


def _write_new(path: Path, columns: tuple[str, ...], rows: list[dict]) -> None:
    stream = path.open("x", encoding="utf-8-sig", newline="")
    try:
        with stream:
            writer = csv.DictWriter(stream, fieldnames=list(columns))
            writer.writeheader()
            writer.writerows(rows)
    except OSError:
        path.unlink(missing_ok=True)  # only a file this call just created
        raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path, help="sheet for the labeler")
    parser.add_argument("--key", required=True, type=Path, help="ID key; keep private, do not send")
    args = parser.parse_args(argv)

    paths = [args.input.resolve(), args.output.resolve(), args.key.resolve()]
    if len(set(paths)) != 3:
        print("오류: 입력·시트·대응표 경로는 서로 달라야 합니다.", file=sys.stderr)
        return 2
    if not args.input.is_file():
        print("오류: 입력 파일을 찾을 수 없습니다.", file=sys.stderr)
        return 2
    for target in (args.output, args.key):
        if target.exists() or not target.parent.is_dir():
            print("오류: 출력 파일이 이미 있거나 출력 폴더가 없습니다.", file=sys.stderr)
            return 2
    try:
        sheet, key = blind_rows(args.input.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeError, ValueError) as exc:
        print(f"오류: {exc}", file=sys.stderr)
        return 2
    created: list[Path] = []
    try:
        for path, columns, rows in ((args.key, KEY_COLUMNS, key), (args.output, SHEET_COLUMNS, sheet)):
            _write_new(path, columns, rows)
            created.append(path)
    except OSError:
        for path in created:  # never leave a sheet without its key, or a key alone
            path.unlink(missing_ok=True)
        print("오류: 결과 파일을 저장하지 못했습니다.", file=sys.stderr)
        return 2
    print(f"blind sheet rows={len(sheet)} (new IDs, answers removed, order shuffled); "
          "key saved separately - do not send the key to the labeler")
    return 0


if __name__ == "__main__":
    sys.exit(main())
