"""Synthetic fixtures only: provenance, mapping, overlaps, and privacy contracts."""
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from koemokit import ConversationInput, MockPredictor, Prediction
from koemokit._eval_label_mapping import FINE_TO_TAXONOMY
from koemokit.eval_dataset import (
    EvaluationDataError, EvaluationDataset, EvaluationRecord, SplitAssignment,
    aigent_text_sha256, apply_split_assignment, dataset_audit, exact_split_sha256,
    independent_test_gate, load_aihub_dataset, load_evaluation_csv,
    load_split_assignment, overlap_counts, verify_model_binding,
)
from koemokit.eval_inference import evaluation_predictions
from koemokit.taxonomy import TaxonomyPredictor

ROOT = Path(__file__).resolve().parents[1]
MARKER = "PRIVATE_RECORD_DO_NOT_PRINT"


def dump(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return path


def raw_record(tag, code):
    return {"profile": {"emotion": {"type": code}, "private_unused": MARKER},
            "talk": {"id": {"profile-id": MARKER + tag, "talk-id": "talk-" + tag},
                     "content": {"HS01": "first " + tag, "HS02": "second " + tag,
                                 "HS03": "third " + tag, "SS01": MARKER}}}


@pytest.fixture
def inputs(tmp_path):
    train, validation, rows = [], [], []
    codes = ("E10", "E60", "E30", "E50", "E20", "E25")
    for part in ("train", "validation", "test"):
        official = "official_validation" if part == "test" else "official_train"
        for i, code in enumerate(codes):
            tag = f"{part}-{i}"
            raw = raw_record(tag, code)
            (validation if part == "test" else train).append(raw)
            text = f"first {tag} [TURN] second {tag} [TURN] third {tag}"
            rows.append({"official_split": official, "profile_id": MARKER + tag,
                         "talk_id": "talk-" + tag, "label": EMOTIONS[i],
                         "text_sha256": hashlib.sha256(text.encode()).hexdigest(), "partition": part})
    train.append(raw_record("excluded", "E42"))
    train_path = dump(tmp_path / "Training.json", train)
    validation_path = dump(tmp_path / "Validation.json", validation)
    assignment_path = dump(tmp_path / "assignment.json", {
        "version": 2, "private": True, "shareable": False, "contains_source_identifiers": True,
        "label_set_version": "remind-coarse-v2", "random_state": 42, "candidate_count": 200,
        "candidate_seed": 108, "records": rows,
        "balance_score": 0.933333333333, "evaluated_candidate_count": 200, "fallback_used": False,
    })
    assignment = load_split_assignment(assignment_path)
    provenance = {"version": 1, "dataset_release_id": "synthetic-fixture-v1", "annotation_revision": None,
                  "label_set_version": "remind-coarse-v2", "ordered_labels": list(EMOTIONS),
                  "model_version": "fixture-taxonomy", "split_random_state": 42,
                  "exact_split_sha256": exact_split_sha256(assignment)}
    fingerprint = hashlib.sha256(json.dumps(provenance, sort_keys=True, ensure_ascii=False,
                                            separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    state_path = dump(tmp_path / "trainer_state.json", {"checkpoint_provenance": provenance})
    config_path = dump(tmp_path / "config.json", {
        "remind_run_fingerprint": fingerprint, "remind_model_version": "fixture-taxonomy",
        "remind_label_set_version": "remind-coarse-v2", "id2label": {str(i): s for i, s in enumerate(EMOTIONS)},
        "label2id": {s: i for i, s in enumerate(EMOTIONS)},
    })
    (tmp_path / "model.safetensors").write_bytes(b"Synthetic fixture only; not trained weights")
    return dict(train=train_path, validation=validation_path, assignment=assignment_path,
                state=state_path, config=config_path)


EMOTIONS = ("분노", "기쁨", "불안", "당황", "슬픔", "무기력")


def prepared(inputs):
    assignment = load_split_assignment(inputs["assignment"])
    binding = verify_model_binding(assignment, inputs["state"], inputs["config"])
    source = load_aihub_dataset(inputs["train"], inputs["validation"], dataset_id=binding["dataset_id"])
    result = apply_split_assignment(source, assignment)
    binding["raw_source_verified"] = True
    return result, binding


def test_original_mapping_and_exact_membership(inputs):
    dataset, binding = prepared(inputs)
    assert dataset.source_count == 19 and dataset.excluded_count == 1
    assert len(dataset.records) == 18 and binding["status"] == "metadata_binding_matched"
    report = dataset_audit(dataset)
    assert all(v["records"] == 6 for v in report["partitions"].values())
    assert all(v["normalized_dialogues"] == 0 for v in report["overlap_counts"].values())
    assert MARKER not in json.dumps(report) + repr(dataset)
    assert report["independence_verified"] is False
    assert binding["split_parameters"]["candidate_seed"] == 108


@pytest.mark.parametrize("code,label", [("E20", "슬픔"), ("E25", "무기력"), ("E28", "무기력"),
                                         ("E29", "슬픔"), ("E42", None), ("E49", None), ("E60", "기쁨")])
def test_frozen_label_policy_boundaries(code, label):
    assert set(FINE_TO_TAXONOMY) == {f"E{i}" for i in range(10, 70)}
    assert FINE_TO_TAXONOMY[code] == label


def test_aigent_normalized_text_digest_is_not_display_echo_digest():
    item = ConversationInput(" 가\t 나 ", "다\n라", "  ")
    expected = hashlib.sha256("가 나 [TURN] 다 라".encode()).hexdigest()
    assert aigent_text_sha256(item) == expected
    assert aigent_text_sha256(item) != hashlib.sha256(item.text.encode()).hexdigest()


@pytest.mark.parametrize("change", ["text", "label", "profile", "extra", "missing"])
def test_raw_source_or_label_drift_rejected(inputs, change):
    data = json.loads(inputs["train"].read_text(encoding="utf-8"))
    if change == "text": data[0]["talk"]["content"]["HS02"] += "changed"
    if change == "label": data[0]["profile"]["emotion"]["type"] = "E60"
    if change == "profile": data[0]["talk"]["id"]["profile-id"] += "changed"
    if change == "extra": data.append(raw_record("extra", "E10"))
    if change == "missing": data.pop(0)
    dump(inputs["train"], data)
    with pytest.raises(EvaluationDataError): prepared(inputs)


@pytest.mark.parametrize("change", ["unknown_label", "missing_turn", "wrong_root", "duplicate", "long_turn"])
def test_bad_source_schema_is_safe(inputs, change):
    data = json.loads(inputs["train"].read_text(encoding="utf-8"))
    if change == "unknown_label": data[0]["profile"]["emotion"]["type"] = MARKER
    if change == "missing_turn": data[0]["talk"]["content"].pop("HS02")
    if change == "wrong_root": data = {MARKER: data}
    if change == "duplicate": data.append(data[0])
    if change == "long_turn": data[0]["talk"]["content"]["HS01"] = MARKER * 200
    dump(inputs["train"], data)
    with pytest.raises(EvaluationDataError) as exc: prepared(inputs)
    assert MARKER not in str(exc.value)


@pytest.mark.parametrize("field,value", [("private", False), ("shareable", True), ("version", 1),
                                         ("label_set_version", "other"), ("candidate_count", False)])
def test_bad_private_manifest_metadata(inputs, field, value):
    data = json.loads(inputs["assignment"].read_text(encoding="utf-8"))
    data[field] = value
    dump(inputs["assignment"], data)
    with pytest.raises(EvaluationDataError): load_split_assignment(inputs["assignment"])


@pytest.mark.parametrize("change", ["duplicate", "no_test", "label", "hash", "partition", "extra_field"])
def test_bad_private_records(inputs, change):
    data = json.loads(inputs["assignment"].read_text(encoding="utf-8"))
    if change == "duplicate": data["records"].append(data["records"][0])
    if change == "no_test": data["records"] = [r for r in data["records"] if r["partition"] != "test"]
    if change == "label": data["records"][0]["label"] = "상처"
    if change == "hash": data["records"][0]["text_sha256"] = "bad"
    if change == "partition": data["records"][0]["partition"] = MARKER
    if change == "extra_field": data["records"][0]["raw_text"] = MARKER
    dump(inputs["assignment"], data)
    with pytest.raises(EvaluationDataError) as exc: load_split_assignment(inputs["assignment"])
    assert MARKER not in str(exc.value)


@pytest.mark.parametrize("change", ["split_digest", "fingerprint", "label_order", "reverse_map", "seed", "overlay"])
def test_model_binding_mismatches(inputs, change):
    state = json.loads(inputs["state"].read_text(encoding="utf-8"))
    cfg = json.loads(inputs["config"].read_text(encoding="utf-8"))
    if change == "split_digest": state["checkpoint_provenance"]["exact_split_sha256"] = "a" * 64
    if change == "fingerprint": cfg["remind_run_fingerprint"] = "a" * 64
    if change == "label_order": cfg["id2label"]["0"] = "상처"
    if change == "reverse_map": cfg["label2id"]["분노"] = 1
    if change == "seed": state["checkpoint_provenance"]["split_random_state"] = 123
    if change == "overlay": state["checkpoint_provenance"]["annotation_revision"] = 1
    dump(inputs["state"], state)
    dump(inputs["config"], cfg)
    with pytest.raises(EvaluationDataError):
        verify_model_binding(load_split_assignment(inputs["assignment"]), inputs["state"], inputs["config"])


def test_metadata_only_never_reports_text_checks_as_zero(inputs):
    assignment = load_split_assignment(inputs["assignment"])
    dataset = EvaluationDataset("fixture", assignment.records, {}, len(assignment.records))
    pair = dataset_audit(dataset)["overlap_counts"]["train_vs_test"]
    assert pair["normalized_dialogues"] is None and pair["normalized_utterances"] is None


def test_profiles_conversation_keys_and_shared_turns_are_separate(inputs):
    dataset, _ = prepared(inputs)
    first = dataset.records[0]
    other = replace(first, profile_id="other", talk_id="other",
                    conversation=ConversationInput(first.conversation.hs01, "different second"))
    other = replace(other, text_sha256=aigent_text_sha256(other.conversation))
    pair = overlap_counts((first,), (other,))
    assert pair["profile_ids"] == pair["conversation_keys"] == pair["normalized_dialogues"] == 0
    assert pair["normalized_utterances"] == 1
    duplicate = replace(first, official_split="official_validation")
    assert overlap_counts((first,), (duplicate,))["conversation_keys"] == 1


def candidate_inputs(tmp_path, reference, binding):
    import csv
    path = tmp_path / "candidate.csv"
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["id", "hs01", "hs02", "hs03", "label", "profile_id", "talk_id", "official_split"])
        writer.writeheader()
        for i, label in enumerate(EMOTIONS):
            writer.writerow(dict(id=str(i), hs01=f"new first {i}", hs02=f"new second {i}", hs03="",
                                 label=label, profile_id=f"new-{i}", talk_id=f"new-{i}", official_split="new_collection"))
    candidate = load_evaluation_csv(path, dataset_id="new-fixture")
    proof = {"purpose": "independent_test", "dataset_id": candidate.dataset_id, "label_set_version": "remind-coarse-v2",
             "candidate_source_sha256": candidate.source_sha256["candidate_csv"],
             "reference_model_run_fingerprint": binding["run_fingerprint"], "reference_inventory_sha256": binding["split_assignment_sha256"],
             "local_use_permission": "confirmed", "source_reference": "synthetic fixture only", "history_evidence": "test fixture",
             "used_for_training": False, "used_for_model_selection": False, "used_for_threshold_tuning": False, "previously_evaluated": False}
    return candidate, dump(tmp_path / "candidate_provenance.json", proof), path


def test_candidate_gate_is_conditional_not_independence_proof(inputs, tmp_path):
    reference, binding = prepared(inputs)
    candidate, proof, _ = candidate_inputs(tmp_path, reference, binding)
    gate = independent_test_gate(candidate, reference, proof, binding)
    assert gate["eligible_under_declared_history"] is True
    assert gate["independence_verified"] is False


@pytest.mark.parametrize("field,value", [("used_for_training", True), ("used_for_model_selection", None),
    ("used_for_threshold_tuning", "false"), ("previously_evaluated", True), ("local_use_permission", "unreviewed"),
    ("reference_inventory_sha256", "a" * 64), ("history_evidence", ""), ("purpose", "historical_replay")])
def test_candidate_history_gaps_block_formal_prediction(inputs, tmp_path, field, value):
    reference, binding = prepared(inputs)
    candidate, proof, _ = candidate_inputs(tmp_path, reference, binding)
    data = json.loads(proof.read_text(encoding="utf-8")); data[field] = value; dump(proof, data)
    assert independent_test_gate(candidate, reference, proof, binding)["eligible_under_declared_history"] is False


@pytest.mark.parametrize("change", ["reference_overlap", "duplicate", "missing_class", "metadata_only"])
def test_candidate_overlap_and_coverage_block(inputs, tmp_path, change):
    reference, binding = prepared(inputs)
    candidate, proof, _ = candidate_inputs(tmp_path, reference, binding)
    if change == "reference_overlap": candidate = replace(candidate, records=(replace(reference.records[0], partition="test"), *candidate.records[1:]))
    if change == "duplicate": candidate = replace(candidate, records=(*candidate.records, candidate.records[0]))
    if change == "missing_class": candidate = replace(candidate, records=candidate.records[:-1])
    if change == "metadata_only": binding["raw_source_verified"] = False
    assert independent_test_gate(candidate, reference, proof, binding)["eligible_under_declared_history"] is False


def fake_actual_predictor(binding, monkeypatch):
    # Controlled double on the real class; never counts as trained-weight evidence.
    predictor = TaxonomyPredictor()
    monkeypatch.setattr("koemokit.eval_inference._loaded_weights_sha256", lambda metadata: binding["reference_weights_sha256"])
    predictor._model = object()
    predictor._metadata = {"run_fingerprint": binding["run_fingerprint"], "label_set_version": "remind-coarse-v2",
                           "source_kind": "hub", "revision": "b" * 40}
    monkeypatch.setattr(predictor, "predict_conversation", lambda item: Prediction(item.text, "기쁨", 0.8, model_id="fixture", is_mock=False))
    return predictor


def test_prediction_contract_no_text_identifiers_or_metrics(inputs, monkeypatch):
    dataset, binding = prepared(inputs)
    predictor = fake_actual_predictor(binding, monkeypatch)
    progress = []
    report = evaluation_predictions(dataset, predictor, binding=binding, purpose="historical_replay",
                                     progress=lambda done, total: progress.append((done, total)))
    assert report["rows"] == 6 and progress == [(6, 6)]
    assert [r["label_true_id"] for r in report["predictions"]] == list(range(6))
    assert [r["prepared_row_number"] for r in report["predictions"]] == list(range(13, 19))
    assert MARKER not in json.dumps(report) and "first test" not in json.dumps(report)
    assert report["metrics_computed"] is False and report["formal_performance_claim"] is False


def test_mock_unloaded_and_unverified_inputs_are_rejected(inputs, monkeypatch):
    dataset, binding = prepared(inputs)
    for predictor in (MockPredictor(), TaxonomyPredictor()):
        with pytest.raises(EvaluationDataError): evaluation_predictions(dataset, predictor, binding=binding, purpose="historical_replay")
    predictor = fake_actual_predictor(binding, monkeypatch)
    with pytest.raises(EvaluationDataError): evaluation_predictions(dataset, predictor, binding=binding, purpose="independent_test")
    binding["raw_source_verified"] = False
    with pytest.raises(EvaluationDataError): evaluation_predictions(dataset, predictor, binding=binding, purpose="historical_replay")


@pytest.mark.parametrize("change", ["mock", "no_score", "nan", "wrong_label", "echo", "version", "failure"])
def test_wrong_predictions_cannot_produce_report(inputs, monkeypatch, change):
    dataset, binding = prepared(inputs)
    predictor = fake_actual_predictor(binding, monkeypatch)
    fields = dict(label="기쁨", confidence=0.8, is_mock=False, label_set_version="remind-coarse-v2")
    if change == "mock": fields["is_mock"] = True
    if change == "no_score": fields["confidence"] = None
    if change == "nan": fields["confidence"] = float("nan")
    if change == "wrong_label": fields["label"] = "상처"
    if change == "version": fields["label_set_version"] = "other"
    def predict(item):
        if change == "failure": raise RuntimeError("controlled failure")
        return Prediction(MARKER if change == "echo" else item.text, model_id="fixture", **fields)
    monkeypatch.setattr(predictor, "predict_conversation", predict)
    with pytest.raises((EvaluationDataError, RuntimeError)):
        evaluation_predictions(dataset, predictor, binding=binding, purpose="historical_replay")


def cli_args(inputs, output):
    return ["--train-json", str(inputs["train"]), "--validation-json", str(inputs["validation"]),
            "--split-assignment", str(inputs["assignment"]), "--trainer-state", str(inputs["state"]),
            "--model-config", str(inputs["config"]), "--output", str(output)]


def test_prepare_cli_real_process_and_overwrite_protection(inputs, tmp_path):
    output = tmp_path / "audit.json"
    args = [sys.executable, str(ROOT / "examples/prepare_evaluation.py"), *cli_args(inputs, output)]
    completed = subprocess.run(args, capture_output=True, text=True, encoding="utf-8", timeout=30)
    assert completed.returncode == 0, completed.stderr
    before = output.read_bytes()
    assert MARKER not in completed.stdout + completed.stderr + before.decode()
    report = json.loads(before)
    assert report["binding"]["raw_source_verified"] is True
    assert report["independent_test_available"] is False
    assert subprocess.run(args, capture_output=True, timeout=30).returncode == 2
    assert output.read_bytes() == before


def test_failed_cli_never_prints_raw_values_or_creates_success(inputs, tmp_path):
    dump(inputs["train"], {MARKER: "invalid"})
    output = tmp_path / "no_report.json"
    completed = subprocess.run([sys.executable, str(ROOT / "examples/prepare_evaluation.py"), *cli_args(inputs, output)],
                               capture_output=True, text=True, encoding="utf-8", timeout=30)
    assert completed.returncode == 2 and not output.exists()
    assert MARKER not in completed.stdout + completed.stderr


@pytest.mark.parametrize("change", ["label", "missing_metadata", "duplicate_id"])
def test_bad_candidate_csv(inputs, tmp_path, change):
    reference, binding = prepared(inputs)
    _, _, path = candidate_inputs(tmp_path, reference, binding)
    content = path.read_text(encoding="utf-8-sig")
    if change == "label": content = content.replace("분노", MARKER)
    if change == "missing_metadata": content = content.replace("profile_id", "other_column")
    if change == "duplicate_id": content = content.replace("\n1,", "\n0,")
    path.write_text(content, encoding="utf-8-sig")
    with pytest.raises(EvaluationDataError) as exc: load_evaluation_csv(path, dataset_id="new-fixture")
    assert MARKER not in str(exc.value)


def test_independent_cli_is_blocked_before_model_load(inputs, tmp_path):
    reference, binding = prepared(inputs)
    _, proof, path = candidate_inputs(tmp_path, reference, binding)
    data = json.loads(proof.read_text(encoding="utf-8")); data["used_for_model_selection"] = None; dump(proof, data)
    output = tmp_path / "no_predictions.json"
    env = dict(os.environ, KOEMOKIT_MODEL_PATH=MARKER, KOEMOKIT_MODEL_SOURCE="local")
    completed = subprocess.run([sys.executable, str(ROOT / "examples/predict_evaluation.py"),
        *cli_args(inputs, output), "--purpose", "independent_test", "--candidate-csv", str(path),
        "--candidate-dataset-id", "new-fixture", "--candidate-provenance", str(proof)],
        env=env, capture_output=True, text=True, encoding="utf-8", timeout=30)
    assert completed.returncode == 2 and not output.exists()
    assert MARKER not in completed.stdout + completed.stderr


def test_different_actual_model_fingerprint_is_rejected(inputs, monkeypatch):
    dataset, binding = prepared(inputs)
    predictor = fake_actual_predictor(binding, monkeypatch)
    predictor._metadata["run_fingerprint"] = "a" * 64
    with pytest.raises(EvaluationDataError):
        evaluation_predictions(dataset, predictor, binding=binding, purpose="historical_replay")


@pytest.mark.parametrize("change", ["missing", "different"])
def test_weight_identity_required_even_if_run_fingerprint_matches(inputs, monkeypatch, change):
    dataset, binding = prepared(inputs)
    predictor = fake_actual_predictor(binding, monkeypatch)
    if change == "missing": binding["reference_weights_sha256"] = None
    else: monkeypatch.setattr("koemokit.eval_inference._loaded_weights_sha256", lambda metadata: "a" * 64)
    with pytest.raises(EvaluationDataError):
        evaluation_predictions(dataset, predictor, binding=binding, purpose="historical_replay")
