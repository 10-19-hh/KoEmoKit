"""Run an explicit actual model and write private, text-free prediction pairs."""
import sys

from koemokit._console import configure_windows_stdio
from koemokit.eval_dataset import EvaluationDataError, validate_independent_test_gate
from koemokit.eval_inference import evaluation_predictions
from koemokit.taxonomy import create_taxonomy_predictor

from prepare_evaluation import load_inputs, parser, save_report


def main(argv=None):
    arguments = parser("검증한 평가 데이터의 정답·실제 모델 예측 결과를 공급합니다.")
    arguments.add_argument("--purpose", choices=("historical_replay", "independent_test"), required=True)
    args = arguments.parse_args(argv)
    try:
        if args.output.exists():
            raise EvaluationDataError("Existing outputs are not overwritten")
        reference, candidate, report = load_inputs(args)
        gate = report.get("candidate_gate")
        if args.purpose == "independent_test":
            if candidate is None:
                raise EvaluationDataError("Independent test candidate is missing")
            validate_independent_test_gate(candidate, gate, report["binding"])
        if not report["binding"]["raw_source_verified"]:
            raise EvaluationDataError("Raw source verification is required before loading a model")
        if args.purpose == "historical_replay" and candidate is not None:
            raise EvaluationDataError("Do not mix a new candidate with historical replay")
        predictor = create_taxonomy_predictor()
        results = evaluation_predictions(
            candidate if args.purpose == "independent_test" else reference, predictor,
            binding=report["binding"], purpose=args.purpose, candidate_gate=gate,
            progress=lambda done, total: print(f"실제 모델 추론: {done}/{total}", flush=True),
        )
        save_report(args.output, results)
    except Exception:
        # No raw exception, traceback, source path, model logs, or record values.
        print("평가 예측 실패: 데이터 provenance·독립성 조건·실제 모델 설정 또는 출력 경로를 확인하세요.", file=sys.stderr)
        return 2
    print(f"실제 모델 예측 공급 완료: {results['rows']}건, purpose={args.purpose}. 성능 지표는 계산하지 않았습니다.")
    return 0


if __name__ == "__main__":
    configure_windows_stdio()
    raise SystemExit(main())
