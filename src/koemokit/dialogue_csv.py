"""Dialogue CSV input checks, independent of model preprocessing and inference."""
from __future__ import annotations

from .csv_io import CSVValidationError, Rows, Source, _read_csv_records, _records

DIALOGUE_REQUIRED_COLUMNS = ("id", "hs01", "hs02")
UTTERANCE_COLUMNS = ("hs01", "hs02", "hs03")
MAX_UTTERANCE_LENGTH = 2000


def validate_dialogue_rows(rows: Rows, *, require_unique_ids: bool = True) -> None:
    """Validate original dialogue cells without trimming or adding fields."""
    if type(require_unique_ids) is not bool:
        raise ValueError("require_unique_ids는 bool이어야 합니다.")
    columns = _records(rows)
    if not rows:
        raise CSVValidationError("검사할 대화 데이터가 없습니다.")
    missing = set(DIALOGUE_REQUIRED_COLUMNS) - set(columns)
    if missing:
        raise CSVValidationError(f"필수 컬럼 누락: {', '.join(sorted(missing))}")
    seen: set[str] = set()
    for number, row in enumerate(rows, 1):
        identifier = row["id"]
        if not isinstance(identifier, str) or not identifier.strip() or "\x00" in identifier:
            raise CSVValidationError(f"데이터 {number}번째 행: id는 빈 값이 아닌 문자열이어야 합니다.")
        if identifier != identifier.strip():
            raise CSVValidationError(f"데이터 {number}번째 행: id 앞뒤 공백을 제거하세요.")
        if require_unique_ids and identifier in seen:
            raise CSVValidationError(f"데이터 {number}번째 행: 중복된 id입니다.")
        seen.add(identifier)
        for column in UTTERANCE_COLUMNS:
            if column not in row:
                continue
            value = row[column]
            if not isinstance(value, str) or "\x00" in value:
                raise CSVValidationError(f"데이터 {number}번째 행: {column}는 NULL 없는 문자열이어야 합니다.")
            if column != "hs03" and not value.strip():
                raise CSVValidationError(f"데이터 {number}번째 행: {column}는 빈 값이 아닌 문자열이어야 합니다.")
            if len(value) > MAX_UTTERANCE_LENGTH:
                raise CSVValidationError(
                    f"데이터 {number}번째 행: {column}는 {MAX_UTTERANCE_LENGTH:,}자를 초과할 수 없습니다."
                )


def read_dialogue_csv(
    source: Source, *, encoding: str = "utf-8-sig", require_unique_ids: bool = True,
    max_bytes: int = 20 * 1024 * 1024, max_rows: int = 100_000,
) -> list[dict[str, str]]:
    """Read id/hs01/hs02 and optional hs03; retain text, extra cells, and order.

    Missing hs03 stays absent. A present empty hs03 is retained as a string.
    Seekable uploads are read from the start and their cursor is restored.
    """
    rows = _read_csv_records(source, required_columns=DIALOGUE_REQUIRED_COLUMNS,
                             encoding=encoding, max_bytes=max_bytes, max_rows=max_rows)
    validate_dialogue_rows(rows, require_unique_ids=require_unique_ids)
    return rows
