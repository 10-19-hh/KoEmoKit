"""Candidate identity regressions: synthetic inputs, no trained-weight evidence."""
from dataclasses import replace
import hashlib
import importlib.util
import json

import pytest

from koemokit import ConversationInput
from koemokit.eval_dataset import (
    CANDIDATE_FINGERPRINT_VERSION, EvaluationDataError, aigent_text_sha256,
    candidate_fingerprint, independent_test_gate, load_evaluation_csv,
    load_split_assignment, validate_independent_test_gate, verify_model_binding,
)
from koemokit.eval_inference import evaluation_predictions
from koemokit.schema import LABEL_SET_VERSION
from test_eval_dataset import (
    ROOT, MARKER, inputs, prepared, candidate_inputs, dump, cli_args, fake_actual_predictor,
)


@pytest.fixture
def cleared(inputs, tmp_path):
    reference, binding = prepared(inputs)
    candidate, proof, path = candidate_inputs(tmp_path, reference, binding)
    gate = independent_test_gate(candidate, reference, proof, binding)
    assert gate["eligible_under_declared_history"] is True
    return candidate, reference, binding, proof, path, gate


def test_canonical_fingerprint_contract_and_path_independence(cleared, tmp_path):
    candidate, _, binding, _, path, gate = cleared
    def digest(value):
        return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
            separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()
    rows = [{"prepared_row_number": i, "official_split": r.official_split,
             "profile_id": r.profile_id, "talk_id": r.talk_id, "partition": "test",
             "label": r.label, "text_sha256": aigent_text_sha256(r.conversation),
             "raw_turns_sha256": digest([r.conversation.hs01, r.conversation.hs02, r.conversation.hs03])}
            for i, r in enumerate(candidate.records, 1)]
    expected = digest({"fingerprint_version": "koemokit-candidate-v1",
        "candidate_source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "dataset_id": candidate.dataset_id, "label_set_version": LABEL_SET_VERSION, "records": rows})
    assert candidate_fingerprint(candidate) == gate["candidate_fingerprint"] == expected
    other_path = tmp_path / "renamed.csv"
    other_path.write_bytes(path.read_bytes())
    same = load_evaluation_csv(other_path, dataset_id=candidate.dataset_id)
    assert candidate_fingerprint(same) == expected
    validate_independent_test_gate(same, gate, binding)


MISMATCHES = (
    "dataset_id", "text", "gold", "order", "profile", "talk", "origin", "stale_content_hash",
    "source_digest", "file_after_gate", "deleted_file", "gate_fingerprint", "gate_label_version",
    "gate_source", "gate_dataset_id", "gate_version", "reference_model", "reference_split",
    "reference_weights", "reference_null", "bare_true", "missing_gate", "unapproved_gate",
)


def mismatched(cleared, change):
    candidate, _, binding, _, path, original_gate = cleared
    gate = {**original_gate, "reference_binding": dict(original_gate["reference_binding"])}
    first = candidate.records[0]
    if change == "dataset_id": candidate = replace(candidate, dataset_id="dataset-B")
    if change in ("text", "stale_content_hash"):
        conv = ConversationInput("PRIVATE_TEXT_변경", first.conversation.hs02)
        first = replace(first, conversation=conv)
        if change == "text": first = replace(first, text_sha256=aigent_text_sha256(conv))
    if change == "gold": first = replace(first, label="기쁨")
    if change == "profile": first = replace(first, profile_id="PRIVATE_PROFILE")
    if change == "talk": first = replace(first, talk_id="PRIVATE_TALK")
    if change == "origin": first = replace(first, official_split="other_collection")
    candidate = replace(candidate, records=(first, *candidate.records[1:]))
    if change == "order": candidate = replace(candidate, records=tuple(reversed(candidate.records)))
    if change == "source_digest": candidate = replace(candidate, source_sha256={"candidate_csv": "a" * 64})
    if change == "file_after_gate": path.write_bytes(path.read_bytes() + b"\r\n")
    if change == "deleted_file": path.unlink()
    if change == "gate_fingerprint": gate["candidate_fingerprint"] = "a" * 64
    if change == "gate_label_version": gate["label_set_version"] = "other"
    if change == "gate_source": gate["candidate_source_sha256"] = "a" * 64
    if change == "gate_dataset_id": gate["candidate_dataset_id"] = "dataset-B"
    if change == "gate_version": gate["fingerprint_version"] = "unknown"
    if change.startswith("reference_"):
        key = {"reference_model": "run_fingerprint", "reference_split": "split_assignment_sha256",
               "reference_weights": "reference_weights_sha256"}.get(change)
        if key: gate["reference_binding"][key] = "a" * 64
        else: gate["reference_binding"] = None
    if change == "bare_true": gate = {"eligible_under_declared_history": True}
    if change == "missing_gate": gate = None
    if change == "unapproved_gate": gate["eligible_under_declared_history"] = False
    return candidate, gate, binding


@pytest.mark.parametrize("change", MISMATCHES)
def test_mismatch_before_backend_access_and_safe_error(cleared, change):
    candidate, gate, binding = mismatched(cleared, change)
    class NoBackendAccess:
        def __getattribute__(self, name):
            raise AssertionError("The backend must not be inspected before identity validation")
    with pytest.raises(EvaluationDataError) as exc:
        evaluation_predictions(candidate, NoBackendAccess(), binding=binding,
                               purpose="independent_test", candidate_gate=gate)
    for private in (MARKER, "PRIVATE_TEXT", "PRIVATE_PROFILE", "PRIVATE_TALK", str(candidate.candidate_path)):
        assert private not in str(exc.value)


@pytest.mark.parametrize("change", MISMATCHES)
def test_cli_mismatch_before_factory_and_no_output(cleared, inputs, tmp_path, monkeypatch, capsys, change):
    candidate, gate, binding = mismatched(cleared, change)
    monkeypatch.syspath_prepend(str(ROOT / "examples"))
    spec = importlib.util.spec_from_file_location("gate_test_predict_evaluation", ROOT / "examples/predict_evaluation.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "load_inputs", lambda args: (cleared[1], candidate,
                                                          {"binding": binding, "candidate_gate": gate}))
    def forbidden_factory():
        pytest.fail("Model factory was called for a mismatched candidate/gate")
    monkeypatch.setattr(module, "create_taxonomy_predictor", forbidden_factory)
    output = tmp_path / "must_not_exist.json"
    assert module.main([*cli_args(inputs, output), "--purpose", "independent_test"]) == 2
    assert not output.exists()
    captured = capsys.readouterr()
    for secret in (MARKER, str(tmp_path), "PRIVATE_TEXT", "PRIVATE_PROFILE", "PRIVATE_TALK"):
        assert secret not in captured.out + captured.err


@pytest.mark.parametrize("value", ["MISSING", None, "", "A" * 64, "g" * 64, "a" * 63,
                                   "a" * 64, 42, True, {"token": MARKER}])
def test_provenance_requires_exact_candidate_byte_digest(cleared, value):
    candidate, reference, binding, proof, path, _ = cleared
    data = json.loads(proof.read_text(encoding="utf-8"))
    if value == "MISSING": data.pop("candidate_source_sha256")
    else: data["candidate_source_sha256"] = value
    data["source_reference"] = str(path) + MARKER
    data["history_evidence"] = "secret-token-DO_NOT_PRINT"
    dump(proof, data)
    gate = independent_test_gate(candidate, reference, proof, binding)
    assert gate["eligible_under_declared_history"] is False
    assert "candidate_source_sha256_missing_invalid_or_mismatched" in gate["blocking_reasons"]
    assert gate["candidate_source_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert gate["candidate_fingerprint"] == candidate_fingerprint(candidate)
    assert gate["candidate_dataset_id"] == candidate.dataset_id
    assert gate["label_set_version"] == LABEL_SET_VERSION
    encoded = json.dumps(gate)
    for private in (str(path), MARKER, "secret-token-DO_NOT_PRINT", "new first", "new-0",
                    candidate.records[0].text_sha256):
        assert private not in encoded


@pytest.mark.parametrize("change", ["text", "gold", "bom", "newlines"])
def test_reloaded_csv_cannot_reuse_provenance_or_gate(cleared, change):
    candidate, reference, binding, proof, path, gate = cleared
    original = path.read_bytes()
    if change == "text": payload = original.replace(b"new first 0", b"different first")
    if change == "gold": payload = original.replace("분노".encode(), "기쁨".encode(), 1)
    if change == "bom": payload = original.removeprefix(b"\xef\xbb\xbf")
    if change == "newlines": payload = original.replace(b"\r\n", b"\n")
    assert payload != original
    path.write_bytes(payload)
    updated = load_evaluation_csv(path, dataset_id=candidate.dataset_id)
    assert candidate_fingerprint(updated) != candidate_fingerprint(candidate)
    assert independent_test_gate(updated, reference, proof, binding)["eligible_under_declared_history"] is False
    with pytest.raises(EvaluationDataError): validate_independent_test_gate(updated, gate, binding)


def test_matching_combination_supplies_predictions_and_safe_report(cleared, monkeypatch):
    candidate, _, binding, _, path, gate = cleared
    predictor = fake_actual_predictor(binding, monkeypatch)
    report = evaluation_predictions(candidate, predictor, binding=binding,
                                   purpose="independent_test", candidate_gate=gate)
    assert report["rows"] == 6 and report["independence_verified"] is False
    assert report["candidate_gate"]["candidate_fingerprint"] == candidate_fingerprint(candidate)
    encoded = json.dumps(report)
    for private in (str(path), MARKER, "new first", "new-0", candidate.records[0].text_sha256):
        assert private not in encoded


def test_file_changes_during_prediction_prevent_success_report(cleared, monkeypatch):
    candidate, _, binding, _, path, gate = cleared
    predictor = fake_actual_predictor(binding, monkeypatch)
    def progress(done, total): path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(EvaluationDataError):
        evaluation_predictions(candidate, predictor, binding=binding,
                               purpose="independent_test", candidate_gate=gate, progress=progress)


@pytest.mark.parametrize("field,value", [
    ("candidate_seed", None), ("candidate_seed", True), ("candidate_seed", 41), ("candidate_seed", 242),
    ("candidate_count", 0), ("random_state", False), ("balance_score", float("nan")),
    ("balance_score", float("inf")), ("balance_score", True), ("balance_score", -1),
    ("balance_score", 0.2), ("evaluated_candidate_count", 199), ("evaluated_candidate_count", True),
    ("fallback_used", "false"), ("fallback_used", True),
])
def test_private_selection_metadata_rejected(inputs, field, value):
    data = json.loads(inputs["assignment"].read_text(encoding="utf-8"))
    data[field] = value
    dump(inputs["assignment"], data)
    with pytest.raises(EvaluationDataError): load_split_assignment(inputs["assignment"])


@pytest.mark.parametrize("field", ["candidate_seed", "candidate_count", "balance_score",
                                   "evaluated_candidate_count", "fallback_used", "random_state"])
def test_original_private_metadata_fields_required(inputs, field):
    data = json.loads(inputs["assignment"].read_text(encoding="utf-8"))
    del data[field]
    dump(inputs["assignment"], data)
    with pytest.raises(EvaluationDataError): load_split_assignment(inputs["assignment"])


@pytest.mark.parametrize("where", ["state", "provenance"])
@pytest.mark.parametrize("field,value", [("candidate_seed", 109), ("candidate_count", 300),
    ("evaluated_candidate_count", 1000), ("balance_score", 0.1), ("fallback_used", True), ("random_state", 43)])
def test_present_model_selection_metadata_must_agree(inputs, where, field, value):
    state = json.loads(inputs["state"].read_text(encoding="utf-8"))
    config = json.loads(inputs["config"].read_text(encoding="utf-8"))
    recorded = state if where == "state" else state["checkpoint_provenance"]
    recorded[field] = value
    # Keep the run fingerprint valid, so this specifically exercises selection metadata.
    config["remind_run_fingerprint"] = hashlib.sha256(json.dumps(state["checkpoint_provenance"],
        ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()
    dump(inputs["state"], state)
    dump(inputs["config"], config)
    with pytest.raises(EvaluationDataError, match="selection metadata"):
        verify_model_binding(load_split_assignment(inputs["assignment"]), inputs["state"], inputs["config"])


def test_actual_aigent_search_bound_forms_are_accepted(inputs):
    data = json.loads(inputs["assignment"].read_text(encoding="utf-8"))
    for requested, evaluated, fallback, seed in ((1, 200, False, 108), (300, 300, False, 341),
            (200, 1000, True, 242), (1000, 1000, False, 1041), (2000, 1000, False, 1041)):
        data.update(candidate_count=requested, evaluated_candidate_count=evaluated,
                    fallback_used=fallback, candidate_seed=seed)
        dump(inputs["assignment"], data)
        assert load_split_assignment(inputs["assignment"]).candidate_seed == seed
