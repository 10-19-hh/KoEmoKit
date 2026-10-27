"""CSV파트: strict input validation and lossless UTF-8 CSV exchange."""
from __future__ import annotations

import csv
import io
import math
import os
import tempfile
from collections.abc import Mapping, Sequence
from numbers import Real
from pathlib import Path
from typing import BinaryIO, TextIO

Source = str | os.PathLike[str] | TextIO | BinaryIO
Rows = Sequence[Mapping[str, object]]
REQUIRED_COLUMNS = ("id", "text")


class CSVValidationError(ValueError):
    """Invalid CSV structure or cell value; no rows are silently dropped."""


def _columns(names: Sequence[str]) -> list[str]:
    if isinstance(names, (str, bytes)) or not isinstance(names, Sequence):
        raise CSVValidationError("컬럼 이름은 문자열 목록이어야 합니다.")
    result = list(names)
    if not result or any(
        not isinstance(name, str) or not name.strip() or name != name.strip()
        or any(c in name for c in "\x00\r\n") for name in result
    ):
        raise CSVValidationError("빈 컬럼명, 앞뒤 공백, 제어 문자는 허용하지 않습니다.")
    if len(result) != len(set(result)):
        raise CSVValidationError("중복된 컬럼 이름이 있습니다.")
    return result


def _records(rows: Rows) -> list[str]:
    if isinstance(rows, (str, bytes)) or not isinstance(rows, Sequence):
        raise TypeError("rows는 딕셔너리들의 리스트 또는 튜플이어야 합니다.")
    if not rows:
        return []
    if not isinstance(rows[0], Mapping):
        raise CSVValidationError("각 행은 딕셔너리 형식이어야 합니다.")
    columns = _columns(list(rows[0]))
    for number, row in enumerate(rows, 1):
        if not isinstance(row, Mapping) or set(row) != set(columns):
            raise CSVValidationError(f"데이터 {number}번째 행: 컬럼 구성이 다릅니다.")
    return columns


def validate_input(rows: Rows, *, require_unique_ids: bool = True) -> None:
    """Check id/text and row shape without modifying the supplied records."""
    if type(require_unique_ids) is not bool:
        raise ValueError("require_unique_ids는 bool이어야 합니다.")
    columns = _records(rows)
    if not rows:
        raise CSVValidationError("분석할 데이터가 없습니다.")
    missing = set(REQUIRED_COLUMNS) - set(columns)
    if missing:
        raise CSVValidationError(f"필수 컬럼 누락: {', '.join(sorted(missing))}")
    seen: set[str] = set()
    for number, row in enumerate(rows, 1):
        for column in REQUIRED_COLUMNS:
            value = row[column]
            if not isinstance(value, str) or not value.strip() or "\x00" in value:
                raise CSVValidationError(f"데이터 {number}번째 행: {column}는 빈 값이 아닌 문자열이어야 합니다.")
        identifier = row["id"]
        if identifier != identifier.strip():
            raise CSVValidationError(f"데이터 {number}번째 행: id 앞뒤 공백을 제거하세요.")
        if require_unique_ids and identifier in seen:
            raise CSVValidationError(f"데이터 {number}번째 행: 중복된 id입니다.")
        seen.add(identifier)


def _read_csv_records(
    source: Source, *, required_columns: Sequence[str], encoding: str = "utf-8-sig",
    max_bytes: int = 20 * 1024 * 1024, max_rows: int = 100_000,
) -> list[dict[str, str]]:
    """Parse shared CSV structure while preserving cells and stream position."""
    for name, value in (("max_bytes", max_bytes), ("max_rows", max_rows)):
        if type(value) is not int or value < 1:
            raise ValueError(f"{name}는 양의 정수여야 합니다.")
    if isinstance(source, (str, os.PathLike)):
        with Path(source).open("rb") as stream:
            content = stream.read(max_bytes + 1)
    elif hasattr(source, "read"):
        position = None
        try:
            position = source.tell()
            source.seek(0)
        except (AttributeError, OSError):
            position = None
        try:
            content = source.read(max_bytes + 1)
        finally:
            if position is not None:
                source.seek(position)
    else:
        raise TypeError("source는 CSV 경로 또는 열린 파일이어야 합니다.")
    if not isinstance(content, (str, bytes)):
        raise TypeError("read()는 str 또는 bytes를 반환해야 합니다.")
    size = len(content) if isinstance(content, bytes) else len(content.encode("utf-8"))
    if size > max_bytes:
        raise CSVValidationError(f"파일 크기가 제한({max_bytes} bytes)을 초과했습니다.")
    try:
        text = content.decode(encoding) if isinstance(content, bytes) else content
    except UnicodeDecodeError as exc:
        raise CSVValidationError(f"{encoding}으로 읽을 수 없습니다. CSV 인코딩을 확인하세요.") from exc
    text = text.removeprefix("\ufeff")
    if "\x00" in text:
        raise CSVValidationError("NULL 문자가 있습니다. 텍스트 CSV인지 확인하세요.")
    reader = csv.reader(io.StringIO(text, newline=""), strict=True)
    rows: list[dict[str, str]] = []
    try:
        header = _columns(next(reader, []))
        missing = set(required_columns) - set(header)
        if missing:
            raise CSVValidationError(f"필수 컬럼 누락: {', '.join(sorted(missing))}")
        for values in reader:
            # Empty physical lines are formatting, not records with blank cells.
            if not values:
                continue
            if len(values) != len(header):
                raise CSVValidationError(f"CSV {reader.line_num}행 부근: 컬럼 개수가 다릅니다.")
            if len(rows) >= max_rows:
                raise CSVValidationError(f"행 수가 제한({max_rows})을 초과했습니다.")
            rows.append(dict(zip(header, values)))
    except csv.Error as exc:
        raise CSVValidationError(f"CSV {reader.line_num}행 부근: 잘못된 CSV 형식입니다.") from exc
    return rows


def read_csv(
    source: Source, *, encoding: str = "utf-8-sig", require_unique_ids: bool = True,
    max_bytes: int = 20 * 1024 * 1024, max_rows: int = 100_000,
) -> list[dict[str, str]]:
    """Read a path or uploaded file. Seekable streams are rewound then restored.

    All cells remain strings, including '001', 'NA', and 'False'. A UTF-8 BOM
    is accepted. Other encodings (e.g. cp949) must be explicitly requested.
    """
    rows = _read_csv_records(source, required_columns=REQUIRED_COLUMNS, encoding=encoding,
                             max_bytes=max_bytes, max_rows=max_rows)
    validate_input(rows, require_unique_ids=require_unique_ids)
    return rows


def _cell(value: object, *, excel_safe: bool) -> object:
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, str):
        if "\x00" in value:
            raise CSVValidationError("셀에 NULL 문자가 있습니다.")
        if excel_safe and value and (
            value.lstrip().startswith(("=", "+", "-", "@")) or value[0] in "\t\r\n"
        ):
            return "'" + value
        return value
    if isinstance(value, Real):
        try:
            if math.isfinite(float(value)):
                return value
        except (ValueError, OverflowError):
            pass
    raise CSVValidationError("셀은 문자열, 유한한 숫자, bool, None만 지원합니다.")


def csv_bytes(rows: Rows, *, excel_safe: bool = False) -> bytes:
    """CSV bytes for download; None becomes blank. No model interpretation.

    excel_safe=True prefixes potentially formula-like text with an apostrophe.
    That display copy is intentionally not a lossless round-trip of raw text.
    """
    columns = _records(rows)
    if not rows:
        raise CSVValidationError("저장할 행이 없습니다.")
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow([_cell(name, excel_safe=excel_safe) for name in columns])
    for row in rows:
        writer.writerow([_cell(row[name], excel_safe=excel_safe) for name in columns])
    return buffer.getvalue().encode("utf-8-sig")


def write_bytes(destination: str | os.PathLike[str], data: bytes, *, overwrite: bool = False) -> Path:
    """Publish one complete file. Default refuses replacement, including races.

    Uses a same-directory temporary file and hard link (or replace when opted
    in). Unsupported filesystems raise OSError instead of unsafe fallback.
    Parent directory must already exist. This is not a multi-file transaction.
    """
    if not isinstance(data, bytes):
        raise TypeError("data는 bytes여야 합니다.")
    path = Path(destination)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(data)
        if overwrite:
            os.replace(temporary, path)
        else:
            os.link(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)
    return path


def write_csv(destination: str | os.PathLike[str], rows: Rows, *, overwrite: bool = False,
              excel_safe: bool = False) -> Path:
    """Validate/serialize all rows before touching the destination."""
    return write_bytes(destination, csv_bytes(rows, excel_safe=excel_safe), overwrite=overwrite)
