"""CSV integration example using the team's explicit development mock.

Run from repository root after installing koemokit:
    python examples/csv_demo.py
"""
from pathlib import Path
import tempfile

from koemokit._console import configure_windows_stdio
from koemokit.batch import analyze_rows, results_json_bytes, summarize_results
from koemokit.csv_adapter import create_mock_analyzer
from koemokit.csv_io import read_csv, write_bytes, write_csv


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    rows = read_csv(root / "data/examples/sample_sentences.csv")
    results = analyze_rows(rows, create_mock_analyzer(), use_batch=True)
    # Unique output directory: rerunning the example never overwrites user data.
    output = Path(tempfile.mkdtemp(prefix="koemokit-csv-demo-"))
    write_csv(output / "results.csv", results)
    write_bytes(output / "results.json", results_json_bytes(results))
    print("[팀 Mock 예제] 실제 AI 추론이나 성능 평가가 아닙니다.")
    print("결과에 is_mock=True, model_id=mock-v1, label_set_version을 함께 저장합니다.")
    print("Mock의 confidence와 검토 여부 미판정 값은 빈칸/None으로 유지합니다.")
    print(summarize_results(results))
    print(f"결과 저장 경로: {output}")


if __name__ == "__main__":
    configure_windows_stdio()
    main()
