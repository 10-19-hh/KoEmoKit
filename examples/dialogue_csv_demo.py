"""Read, validate, and round-trip example dialogues without a prediction API.

Run from the repository root after installation:
    python examples/dialogue_csv_demo.py
"""
from pathlib import Path
import tempfile

from koemokit._console import configure_windows_stdio
from koemokit.csv_io import write_csv
from koemokit.dialogue_csv import read_dialogue_csv


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    rows = read_dialogue_csv(root / "data/examples/sample_dialogues.csv")
    destination = Path(tempfile.mkdtemp(prefix="koemokit-dialogue-csv-")) / "dialogues.csv"
    write_csv(destination, rows)
    if read_dialogue_csv(destination) != rows:
        raise RuntimeError("저장 후 대화 원문 또는 컬럼이 변경되었습니다.")
    print(f"대화 CSV 검증 완료: {len(rows)}행")
    print("필수 발화·길이·ID 검사 및 원문·선택 발화·추가 컬럼 보존을 확인했습니다.")
    print("이 예제는 입력 형식 검사이며 감정 분석을 실행하지 않습니다.")
    print(f"다시 읽기까지 확인한 CSV: {destination}")


if __name__ == "__main__":
    configure_windows_stdio()
    main()
