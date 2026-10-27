"""Dialogue CSV input contracts; no model or dialogue API is required."""
import copy
import io

import pytest

from koemokit.csv_io import CSVValidationError, csv_bytes, read_csv, write_csv
from koemokit.dialogue_csv import read_dialogue_csv, validate_dialogue_rows


@pytest.fixture
def dialogue_rows():
    return [
        {"id": "001", "hs01": '  오늘은, "괜찮아"라고 말했다.  ',
         "hs02": "첫째 줄\r\n둘째 줄", "hs03": "", "note": "NA"},
        {"id": "002", "hs01": "다음에 다시 이야기하자.",
         "hs02": "응, 내일 만나자.", "hs03": "  ", "note": "False"},
    ]


def test_dialogue_file_roundtrip_preserves_all_cells_and_rows(tmp_path, dialogue_rows):
    original = copy.deepcopy(dialogue_rows)
    path = tmp_path / "대화 입력.csv"
    write_csv(path, dialogue_rows)

    assert path.read_bytes().startswith(b"\xef\xbb\xbf")
    assert read_dialogue_csv(path) == original
    assert dialogue_rows == original
    assert dialogue_rows[0]["id"] == "001"


def test_header_order_and_extra_metadata_are_preserved():
    text = 'note,hs02,id,hs01\nNA,두 번째 말,001," 첫 번째 말 "\n'
    rows = read_dialogue_csv(io.StringIO(text))

    assert list(rows[0]) == ["note", "hs02", "id", "hs01"]
    assert rows == [{"note": "NA", "hs02": "두 번째 말", "id": "001", "hs01": " 첫 번째 말 "}]


def test_optional_third_utterance_column_can_be_absent():
    rows = [{"id": "001", "hs01": "첫 발화", "hs02": "둘째 발화"}]

    validate_dialogue_rows(rows)
    restored = read_dialogue_csv(io.BytesIO(csv_bytes(rows)))
    assert restored == rows
    assert "hs03" not in restored[0]


@pytest.mark.parametrize("third", ["", " \t ", "선택적으로 추가한 세 번째 발화"])
def test_optional_third_utterance_is_preserved_without_trimming(third):
    rows = [{"id": "001", "hs01": "  첫 발화  ", "hs02": "둘째 발화", "hs03": third}]

    validate_dialogue_rows(rows)
    assert read_dialogue_csv(io.BytesIO(csv_bytes(rows))) == rows


@pytest.mark.parametrize("field", ["hs01", "hs02"])
@pytest.mark.parametrize("value", ["", " \t\n ", None, 7, "말\x00"])
def test_required_utterances_reject_blank_non_string_and_null(field, value):
    row = {"id": "001", "hs01": "첫 발화", "hs02": "둘째 발화", field: value}

    with pytest.raises(CSVValidationError, match=field):
        validate_dialogue_rows([row])


@pytest.mark.parametrize("value", [None, False, "선택 발화\x00"])
def test_present_optional_utterance_requires_null_free_string(value):
    with pytest.raises(CSVValidationError, match="hs03"):
        validate_dialogue_rows([{"id": "001", "hs01": "첫 말", "hs02": "둘째 말", "hs03": value}])


@pytest.mark.parametrize("field", ["hs01", "hs02", "hs03"])
def test_utterance_limit_counts_unicode_characters_in_original_text(field):
    row = {"id": "001", "hs01": "첫 말", "hs02": "둘째 말", "hs03": ""}
    row[field] = "가" * 2000
    validate_dialogue_rows([row])
    assert read_dialogue_csv(io.BytesIO(csv_bytes([row]))) == [row]

    row[field] += "나"
    with pytest.raises(CSVValidationError, match=field):
        read_dialogue_csv(io.BytesIO(csv_bytes([row])))


def test_length_limit_includes_outer_spaces_and_blank_optional_text():
    with pytest.raises(CSVValidationError, match="hs01"):
        validate_dialogue_rows([{"id": "001", "hs01": " " + "가" * 1999 + " ", "hs02": "응"}])
    with pytest.raises(CSVValidationError, match="hs03"):
        validate_dialogue_rows([{"id": "001", "hs01": "첫 말", "hs02": "둘째 말", "hs03": " " * 2001}])


@pytest.mark.parametrize("identifier", ["", "  ", " 001", "001 ", 1])
def test_identifier_is_required_string_without_outer_spaces(identifier):
    with pytest.raises(CSVValidationError, match="id"):
        validate_dialogue_rows([{"id": identifier, "hs01": "첫 말", "hs02": "둘째 말"}])


def test_duplicate_ids_are_rejected_unless_explicitly_allowed(dialogue_rows):
    rows = copy.deepcopy(dialogue_rows)
    rows[1]["id"] = rows[0]["id"]
    content = csv_bytes(rows)

    with pytest.raises(CSVValidationError):
        read_dialogue_csv(io.BytesIO(content))
    validate_dialogue_rows(rows, require_unique_ids=False)
    assert read_dialogue_csv(io.BytesIO(content), require_unique_ids=False) == rows


def test_duplicate_id_option_requires_boolean(dialogue_rows):
    with pytest.raises(ValueError):
        validate_dialogue_rows(dialogue_rows, require_unique_ids="False")


@pytest.mark.parametrize("content", [
    "hs01,hs02\n첫 말,둘째 말\n",
    "id,hs02\n001,둘째 말\n",
    "id,hs01\n001,첫 말\n",
])
def test_missing_required_header_is_reported(content):
    with pytest.raises(CSVValidationError):
        read_dialogue_csv(io.StringIO(content))


@pytest.mark.parametrize("content", [
    "id,hs01,hs02\n",
    "id,hs01,hs02,hs02\n001,첫 말,둘째 말,중복 열\n",
    "id,hs01,hs02,hs03\n001,첫 말,둘째 말\n",
    "id,hs01,hs02\n001,첫 말,둘째 말,추가 셀\n",
    "id,hs01,hs02,note\n001,첫 말,둘째 말,메모\x00\n",
])
def test_dialogue_reader_keeps_strict_table_validation(content):
    with pytest.raises(CSVValidationError):
        read_dialogue_csv(io.StringIO(content))


@pytest.mark.parametrize("rows", [
    [],
    [{"id": "001", "hs01": "첫 말", "hs02": "둘째 말"},
     {"id": "002", "hs01": "다음 말", "hs02": "다음 답", "hs03": "추가"}],
    [None],
])
def test_in_memory_rows_must_have_consistent_record_shape(rows):
    with pytest.raises(CSVValidationError):
        validate_dialogue_rows(rows)


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "cp949"])
def test_dialogue_reader_supports_explicit_korean_encodings(encoding):
    text = "id,hs01,hs02\n001,오늘 어땠어?,괜찮았어.\n"
    assert read_dialogue_csv(io.BytesIO(text.encode(encoding)), encoding=encoding) == [
        {"id": "001", "hs01": "오늘 어땠어?", "hs02": "괜찮았어."},
    ]


def test_upload_cursor_is_restored_for_repeated_reads(dialogue_rows):
    upload = io.BytesIO(csv_bytes(dialogue_rows))
    upload.seek(9)

    assert read_dialogue_csv(upload) == read_dialogue_csv(upload) == dialogue_rows
    assert upload.tell() == 9
    assert not upload.closed


def test_upload_cursor_is_restored_when_dialogue_validation_fails():
    upload = io.BytesIO(b"id,hs01,hs02\n001,first,\n")
    upload.seek(4)

    with pytest.raises(CSVValidationError):
        read_dialogue_csv(upload)
    assert upload.tell() == 4
    assert not upload.closed


def test_byte_limit_is_applied_to_encoded_file_size(dialogue_rows):
    content = csv_bytes(dialogue_rows)
    assert read_dialogue_csv(io.BytesIO(content), max_bytes=len(content)) == dialogue_rows
    with pytest.raises(CSVValidationError):
        read_dialogue_csv(io.BytesIO(content), max_bytes=len(content) - 1)


def test_row_limit_counts_dialogue_records(dialogue_rows):
    content = csv_bytes(dialogue_rows)
    assert read_dialogue_csv(io.BytesIO(content), max_rows=2) == dialogue_rows
    with pytest.raises(CSVValidationError):
        read_dialogue_csv(io.BytesIO(content), max_rows=1)


def test_dialogue_and_text_csv_contracts_remain_independent():
    sentence = "id,text\n001,원래 문장\n"
    dialogue = "id,hs01,hs02\n001,첫 말,둘째 말\n"

    assert read_csv(io.StringIO(sentence)) == [{"id": "001", "text": "원래 문장"}]
    assert read_dialogue_csv(io.StringIO(dialogue)) == [{"id": "001", "hs01": "첫 말", "hs02": "둘째 말"}]
    with pytest.raises(CSVValidationError):
        read_csv(io.StringIO(dialogue))
    with pytest.raises(CSVValidationError):
        read_dialogue_csv(io.StringIO(sentence))
    assert read_csv(io.StringIO(sentence))[0]["text"] == "원래 문장"
