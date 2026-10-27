"""Run the shared conversation mock on CSV rows and save verified results.

Run from the repository root after installation:
    python examples/dialogue_csv_demo.py
"""
from pathlib import Path
import tempfile

from koemokit._console import configure_windows_stdio
from koemokit.csv_adapter import create_mock_conversation_analyzer
from koemokit.csv_io import write_bytes, write_csv
from koemokit.dialogue_batch import (
    analyze_dialogue_rows, dialogue_results_json_bytes,
    read_dialogue_results_csv, summarize_dialogue_results,
)
from koemokit.dialogue_csv import read_dialogue_csv


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    rows = read_dialogue_csv(root / "data/examples/sample_dialogues.csv")
    results = analyze_dialogue_rows(rows, create_mock_conversation_analyzer(), use_batch=True)
    output = Path(tempfile.mkdtemp(prefix="koemokit-dialogue-csv-"))
    write_csv(output / "results.csv", results)
    write_bytes(output / "results.json", dialogue_results_json_bytes(results))
    if read_dialogue_results_csv(output / "results.csv") != results:
        raise RuntimeError("결과를 다시 읽은 뒤 대화 원문 또는 분석 정보가 변경되었습니다.")
    print("[팀 대화 Mock 예제] 실제 학습 모델 추론이나 성능 평가가 아닙니다.")
    print(f"대화 CSV {len(rows)}행 → 대화 입력 {len(rows)}개 → 결과 {len(results)}개")
    print("원래 발화·ID·추가 컬럼과 is_mock=True, confidence=None을 보존합니다.")
    print(summarize_dialogue_results(results))
    print(f"결과 저장 경로: {output}")


if __name__ == "__main__":
    configure_windows_stdio()
    main()
