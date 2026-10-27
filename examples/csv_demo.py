"""CSV파트 integration example. Fixtures below are NOT actual AI predictions.

Run from repository root after installing koemokit:
    python examples/csv_demo.py
"""
from pathlib import Path
import tempfile

from koemokit.batch import analyze_rows, results_json_bytes, summarize_results
from koemokit.csv_io import read_csv, write_bytes, write_csv
from koemokit.schema import Prediction


class ExampleFixtureAnalyzer:
    """Known team sample only; never guesses an emotion for new input."""
    def predict(self, text: str) -> Prediction:
        fixtures = {
            "오늘 계획한 일을 끝내서 마음이 가볍다.": ("기쁨", 0.8),
            "갑자기 일정이 바뀌어서 어떻게 해야 할지 모르겠다.": ("당황", 0.6),
            "계속 기대한 결과가 나오지 않아 속상하다.": ("슬픔", None),
        }
        if text not in fixtures:
            raise ValueError("이 데모는 지정된 예제 문장만 지원합니다.")
        label, confidence = fixtures[text]
        return Prediction(text, label, confidence)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    rows = read_csv(root / "data/examples/sample_sentences.csv")
    results = analyze_rows(rows, ExampleFixtureAnalyzer())
    # Unique output directory: rerunning the example never overwrites user data.
    output = Path(tempfile.mkdtemp(prefix="koemokit-csv-demo-"))
    write_csv(output / "results.csv", results)
    write_bytes(output / "results.json", results_json_bytes(results))
    print("[가상 예제] 실제 AI 추론이나 성능 평가가 아닙니다.")
    print(summarize_results(results))
    print(f"결과 저장 경로: {output}")


if __name__ == "__main__":
    main()
