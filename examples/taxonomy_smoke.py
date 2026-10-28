"""Run only authored examples and record real inference provenance, not accuracy."""
from dataclasses import asdict
import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
import platform

from koemokit import ConversationInput, predict_conversations
from koemokit.csv_io import write_bytes
from koemokit.dialogue_batch import read_dialogue_results_csv
from koemokit.taxonomy import create_taxonomy_predictor
from koemokit.web_workflow import analyze_dialogue_upload


def main():
    parser = argparse.ArgumentParser(description="직접 작성한 대화로 실제 taxonomy 추론·저장을 확인합니다.")
    parser.add_argument("--output", type=Path, required=True, help="새 JSON 보고서 경로")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("기존 보고서를 덮어쓰지 않습니다. 새 경로를 지정하세요.")
    predictor = create_taxonomy_predictor()
    examples = [ConversationInput("내일 발표가 있어.", "실수할까 봐 계속 걱정돼."),
                ConversationInput("프로젝트를 끝냈어.", "마음이 가벼워.", "이제 좀 쉬려고.")]
    predictions = predict_conversations(examples, predictor=predictor)
    metadata = predictor.metadata
    root = Path(metadata["source"])
    hashes = {}
    if root.is_dir():
        paths = [root / name for name in ("config.json", "model.safetensors", "tokenizer.json",
                 "tokenizer_config.json", "vocab.txt", "run_config.json", "label_classes.json")]
        paths += [root / folder / name for folder, names in (
            ("model", ("config.json", "model.safetensors")),
            ("tokenizer", ("tokenizer.json", "tokenizer_config.json", "vocab.txt", "special_tokens_map.json")),
        ) for name in names]
        for path in paths:
            if path.is_file():
                digest = hashlib.sha256()
                with path.open("rb") as stream:
                    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                        digest.update(chunk)
                hashes[path.relative_to(root).as_posix()] = digest.hexdigest()
        metadata["source"] = "local_artifact"  # Do not publish a personal absolute path.
    sample = Path(__file__).resolve().parents[1] / "data/examples/sample_dialogues.csv"
    report = analyze_dialogue_upload(sample.read_bytes(), predictor)
    if read_dialogue_results_csv(BytesIO(report.csv_data)) != report.results \
            or json.loads(report.json_data) != {"results": report.results, "summary": report.summary}:
        raise RuntimeError("CSV/JSON round trip did not preserve inference results")
    output = {
        "verification": "real_weights_synthetic_smoke", "performance_evaluation": False,
        "python": platform.python_version(), "metadata": metadata, "artifact_sha256": hashes,
        "predictions": [asdict(result) for result in predictions],
        "csv_web_workflow": {"rows": len(report.results), "round_trip": "passed"},
    }
    write_bytes(args.output, (json.dumps(output, ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode("utf-8"))
    print("실제 가중치의 2·3발화 추론 및 CSV/JSON 저장 확인 완료. 정확도 평가는 아닙니다.")


if __name__ == "__main__":
    main()
