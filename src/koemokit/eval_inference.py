"""Supply gold/prediction pairs to the evaluation owner; no metric implementation."""
from __future__ import annotations

from datetime import datetime, timezone
import math
from pathlib import Path
from typing import Callable

from .api import predict_conversation
from .eval_dataset import EvaluationDataError, EvaluationDataset, sha256_file, validate_independent_test_gate
from .schema import EMOTION_LABELS, LABEL_SET_VERSION, Prediction
from .taxonomy import TaxonomyPredictor


def _loaded_weights_sha256(metadata: dict) -> str:
    if metadata.get("source_kind") == "local":
        root = Path(metadata["source"]).expanduser()
        directory = root / "model" if (root / "model").is_dir() else root
        path = directory / "model.safetensors"
    elif metadata.get("source_kind") == "hub" and metadata.get("revision"):
        from huggingface_hub import hf_hub_download
        path = hf_hub_download(metadata["source"], "model.safetensors",
                               revision=metadata["revision"], local_files_only=True)
    else:
        raise EvaluationDataError("Actual weight provenance is unavailable")
    return sha256_file(path)


def evaluation_predictions(dataset: EvaluationDataset, predictor: TaxonomyPredictor, *,
                           binding: dict, purpose: str, candidate_gate: dict | None = None,
                           progress: Callable[[int, int], None] | None = None) -> dict:
    """Infer each test conversation once and emit no raw text or source IDs.

    Historical replay remains historical even if overlaps are zero. Independent
    mode requires the separately checked provenance gate, and remains conditional
    on the supplied history. A MockPredictor is rejected before any call.
    """
    if purpose == "independent_test":
        validate_independent_test_gate(dataset, candidate_gate, binding)
    if not isinstance(predictor, TaxonomyPredictor) or not predictor.is_loaded:
        raise EvaluationDataError("Evaluation requires an explicitly loaded TaxonomyPredictor")
    if binding.get("raw_source_verified") is not True or binding.get("status") != "metadata_binding_matched":
        raise EvaluationDataError("Evaluation requires raw source and model membership verification")
    if purpose not in ("historical_replay", "independent_test"):
        raise EvaluationDataError("Select historical_replay or independent_test explicitly")
    metadata = predictor.metadata
    if metadata.get("run_fingerprint") != binding.get("run_fingerprint") \
            or metadata.get("label_set_version") != LABEL_SET_VERSION:
        raise EvaluationDataError("Loaded model does not match the reference inventory")
    selected = [(number, record) for number, record in enumerate(dataset.records, 1) if record.partition == "test"]
    if not selected or any(record.conversation is None or record.label not in EMOTION_LABELS for _, record in selected):
        raise EvaluationDataError("No complete test conversations are available")
    # Do not serialize local source paths from the predictor metadata.
    safe_metadata = {key: metadata.get(key) for key in (
        "source_kind", "revision", "model_version", "run_fingerprint", "label_set_version",
        "preprocessing_version", "max_length", "device", "torch_version", "transformers_version",
    )}
    expected_weights = binding.get("reference_weights_sha256")
    if not expected_weights:
        raise EvaluationDataError("Reference safetensors weights are required to establish model identity")
    actual_weights = _loaded_weights_sha256(metadata)
    if actual_weights != expected_weights:
        raise EvaluationDataError("Loaded weights do not match the reference training artifact")
    safe_metadata["model_weight_sha256"] = actual_weights
    rows = []
    model_id = None
    for done, (number, record) in enumerate(selected, 1):
        result = predict_conversation(record.conversation, predictor=predictor)
        if not isinstance(result, Prediction) or result.is_mock is not False \
                or result.text != record.conversation.text or result.label not in EMOTION_LABELS \
                or result.label_set_version != LABEL_SET_VERSION \
                or not isinstance(result.model_id, str) or not result.model_id.strip() \
                or isinstance(result.confidence, bool) or not isinstance(result.confidence, (int, float)) \
                or not math.isfinite(result.confidence) or not 0 <= result.confidence <= 1:
            raise EvaluationDataError("Actual model prediction violates the evaluation contract")
        if model_id is not None and model_id != result.model_id:
            raise EvaluationDataError("Model identity changed during evaluation")
        model_id = result.model_id
        rows.append({"prepared_row_number": number, "label_true": record.label,
                     "label_true_id": EMOTION_LABELS.index(record.label), "label_pred": result.label,
                     "label_pred_id": EMOTION_LABELS.index(result.label), "confidence": result.confidence,
                     "model_id": result.model_id, "is_mock": False, "label_set_version": LABEL_SET_VERSION})
        if progress is not None and (done % 250 == 0 or done == len(selected)):
            progress(done, len(selected))
    if purpose == "independent_test":
        validate_independent_test_gate(dataset, candidate_gate, binding)
    return {"schema_version": 1, "purpose": purpose, "dataset_id": dataset.dataset_id,
            "source_sha256": dict(dataset.source_sha256), "created_at": datetime.now(timezone.utc).isoformat(),
            "model": safe_metadata, "binding": dict(binding), "label_order": list(EMOTION_LABELS),
            "rows": len(rows), "predictions": rows, "candidate_gate": candidate_gate,
            "independence_verified": False, "metrics_computed": False,
            "formal_performance_claim": False,
            "scope_note": "Historical replay only" if purpose == "historical_replay" else "Eligible under declared history; history is not independently proven"}
