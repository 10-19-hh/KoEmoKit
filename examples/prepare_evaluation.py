"""Audit private Aigent source/split files without printing text or IDs."""
import argparse
import json
from pathlib import Path
import sys

from koemokit._console import configure_windows_stdio
from koemokit.csv_io import write_bytes
from koemokit.eval_dataset import (
    EvaluationDataError, EvaluationDataset, apply_split_assignment, dataset_audit,
    independent_test_gate, load_aihub_dataset, load_evaluation_csv,
    load_split_assignment, verify_model_binding,
)


def parser(description="평가 데이터의 출처·분할·중복을 검증합니다."):
    result = argparse.ArgumentParser(description=description)
    result.add_argument("--split-assignment", type=Path, required=True)
    result.add_argument("--trainer-state", type=Path, required=True)
    result.add_argument("--model-config", type=Path, required=True)
    result.add_argument("--train-json", type=Path)
    result.add_argument("--validation-json", type=Path)
    result.add_argument("--candidate-csv", type=Path)
    result.add_argument("--candidate-dataset-id")
    result.add_argument("--candidate-provenance", type=Path)
    result.add_argument("--output", type=Path, required=True)
    return result


def load_inputs(args):
    assignment = load_split_assignment(args.split_assignment)
    binding = verify_model_binding(assignment, args.trainer_state, args.model_config)
    if bool(args.train_json) != bool(args.validation_json):
        raise EvaluationDataError("Both official source JSON files are required together")
    if args.train_json:
        dataset = load_aihub_dataset(args.train_json, args.validation_json, dataset_id=binding["dataset_id"])
        dataset = apply_split_assignment(dataset, assignment)
        binding["raw_source_verified"] = True
    else:
        dataset = EvaluationDataset(binding["dataset_id"], assignment.records,
                                    {"private_split_assignment": assignment.file_sha256}, len(assignment.records))
    report = {"schema_version": 1, "binding": binding, "dataset": dataset_audit(dataset),
              "formal_performance_evaluation": False, "metrics_computed": False,
              "scope": "raw_source_and_membership" if args.train_json else "metadata_only",
              "independent_test_available": False}
    candidate = None
    flags = (args.candidate_csv, args.candidate_dataset_id, args.candidate_provenance)
    if any(flags):
        if not all(flags):
            raise EvaluationDataError("Candidate CSV, dataset ID, and provenance are all required")
        candidate = load_evaluation_csv(args.candidate_csv, dataset_id=args.candidate_dataset_id)
        report["candidate_gate"] = independent_test_gate(candidate, dataset, args.candidate_provenance, binding)
    return dataset, candidate, report


def save_report(path, report):
    write_bytes(path, (json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode("utf-8"))


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        if args.output.exists():
            raise EvaluationDataError("Existing output files are not overwritten")
        dataset, _, report = load_inputs(args)
        save_report(args.output, report)
    except (EvaluationDataError, OSError, TypeError, ValueError):
        print("평가 데이터 검증 실패: 입력 형식·분할·라벨·모델 provenance 또는 출력 경로를 확인하세요.", file=sys.stderr)
        return 2
    print(f"평가 데이터 점검 완료: {len(dataset.records)}건. 독립 Test 확정이나 성능 평가 결과는 아닙니다.")
    if report.get("candidate_gate", {}).get("eligible_under_declared_history") is False:
        return 2
    return 0


if __name__ == "__main__":
    configure_windows_stdio()
    raise SystemExit(main())
