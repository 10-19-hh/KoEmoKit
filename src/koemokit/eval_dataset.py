"""Local-only evaluation provenance and overlap checks; never computes metrics.

Identifiers and text stay in memory. Reports contain aggregates and whole-file
digests only; no record identifiers, per-record hashes, or utterances.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
import hashlib
import json
import math
from pathlib import Path
import re
import unicodedata

from ._eval_label_mapping import FINE_TO_TAXONOMY
from .dialogue_csv import read_dialogue_csv
from .schema import ConversationInput, EMOTION_LABELS, LABEL_SET_VERSION

PARTITIONS = ("train", "validation", "test")
OFFICIAL_SPLITS = ("official_train", "official_validation")
_HEX = re.compile(r"[0-9a-f]{64}")
_OPAQUE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")
MAX_JSON_BYTES = 256 * 1024 * 1024
CANDIDATE_FINGERPRINT_VERSION = "koemokit-candidate-v1"


class EvaluationDataError(ValueError):
    """Value-safe error: do not attach source text, identifiers, or paths."""


def _normalize(value: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", value).strip())


def _fold(value: str) -> str:
    # Aigent group_split._normalized_for_overlap lowercases ASCII only.
    return re.sub(r"[A-Z]", lambda match: match[0].lower(), _normalize(value))


def _string(value, *, opaque=False) -> str:
    if not isinstance(value, str) or not value.strip() or "\x00" in value:
        raise EvaluationDataError("A required metadata string is invalid")
    result = _normalize(value)
    if opaque and not _OPAQUE.fullmatch(result):
        raise EvaluationDataError("Dataset IDs must be short opaque identifiers")
    return result


def _digest(value) -> str:
    if not isinstance(value, str) or not _HEX.fullmatch(value):
        raise EvaluationDataError("A required SHA-256 value is invalid")
    return value


def sha256_file(path: str | Path) -> str:
    result = hashlib.sha256()
    try:
        with Path(path).open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                result.update(chunk)
    except OSError as exc:
        raise EvaluationDataError("A local provenance file could not be read") from exc
    return result.hexdigest()


def _json(path: str | Path):
    try:
        with Path(path).open("rb") as stream:
            data = stream.read(MAX_JSON_BYTES + 1)
        if len(data) > MAX_JSON_BYTES:
            raise EvaluationDataError("JSON exceeds the evaluation input limit")
        return json.loads(data.decode("utf-8-sig")), hashlib.sha256(data).hexdigest()
    except (OSError, UnicodeError, ValueError) as exc:
        raise EvaluationDataError("A local evaluation JSON file is invalid or unavailable") from exc


@dataclass(frozen=True)
class EvaluationRecord:
    official_split: str
    profile_id: str = field(repr=False)
    talk_id: str = field(repr=False)
    label: str
    text_sha256: str = field(repr=False)
    partition: str = "unassigned"
    conversation: ConversationInput | None = field(default=None, repr=False)

    @property
    def key(self):
        return self.official_split, self.profile_id, self.talk_id, self.text_sha256


@dataclass(frozen=True)
class EvaluationDataset:
    dataset_id: str
    records: tuple[EvaluationRecord, ...] = field(repr=False)
    source_sha256: Mapping[str, str]
    source_count: int
    excluded_count: int = 0
    candidate_path: Path | None = field(default=None, repr=False, compare=False)


@dataclass(frozen=True)
class SplitAssignment:
    records: tuple[EvaluationRecord, ...] = field(repr=False)
    file_sha256: str
    random_state: int
    candidate_count: int
    candidate_seed: int
    balance_score: float
    evaluated_candidate_count: int
    fallback_used: bool


def aigent_text_sha256(conversation: ConversationInput) -> str:
    text = " [TURN] ".join(_normalize(turn) for turn in conversation.turns)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_aihub_dataset(train_json: str | Path, validation_json: str | Path, *,
                       dataset_id: str) -> EvaluationDataset:
    """Prepare the original deterministic v2 mapping (annotation_revision=None).

    Only HS user turns enter ConversationInput; SS and other profile fields are
    ignored. Unknown fine codes fail, E40..E49 are counted/excluded, E25/E28 map
    to lethargy. No new split is generated.
    """
    dataset_id = _string(dataset_id, opaque=True)
    records = []
    sources = {}
    total = excluded = 0
    for official, path in zip(OFFICIAL_SPLITS, (train_json, validation_json)):
        payload, digest = _json(path)
        if not isinstance(payload, list) or not payload:
            raise EvaluationDataError("AI Hub input must be a non-empty record array")
        sources[official] = digest
        for row, raw in enumerate(payload, 1):
            total += 1
            try:
                code = _string(raw["profile"]["emotion"]["type"])
                if code not in FINE_TO_TAXONOMY:
                    raise EvaluationDataError("Unknown source fine-label code")
                content = raw["talk"]["content"]
                conversation = ConversationInput(content["HS01"], content["HS02"], content.get("HS03"))
                profile = _string(raw["talk"]["id"]["profile-id"])
                talk = _string(raw["talk"]["id"]["talk-id"])
                label = FINE_TO_TAXONOMY[code]
            except (TypeError, ValueError, KeyError, AttributeError) as exc:
                raise EvaluationDataError(f"AI Hub record {row} has invalid fields or labels") from exc
            if label is None:
                excluded += 1
                continue
            records.append(EvaluationRecord(official, profile, talk, label,
                                             aigent_text_sha256(conversation), conversation=conversation))
    if not records:
        raise EvaluationDataError("No taxonomy-v2 records remain")
    if len({r.key for r in records}) != len(records):
        raise EvaluationDataError("Prepared source contains duplicate exact record keys")
    return EvaluationDataset(dataset_id, tuple(records), sources, total, excluded)


def load_evaluation_csv(path: str | Path, *, dataset_id: str) -> EvaluationDataset:
    """New evaluation data: id,hs01,hs02,[hs03],label,profile_id,talk_id,official_split."""
    dataset_id = _string(dataset_id, opaque=True)
    try:
        # Read one byte snapshot: validation and its digest refer to the same input.
        from io import BytesIO
        with Path(path).open("rb") as stream:
            payload = stream.read(20 * 1024 * 1024 + 1)
        rows = read_dialogue_csv(BytesIO(payload))
    except (OSError, ValueError, TypeError) as exc:
        raise EvaluationDataError("Evaluation CSV failed input validation") from exc
    records = []
    for number, row in enumerate(rows, 1):
        try:
            label = row["label"]
            if label not in EMOTION_LABELS:
                raise EvaluationDataError("Expected an exact taxonomy-v2 gold label")
            conversation = ConversationInput(row["hs01"], row["hs02"], row.get("hs03"))
            records.append(EvaluationRecord(
                _string(row["official_split"]), _string(row["profile_id"]), _string(row["talk_id"]),
                label, aigent_text_sha256(conversation), "test", conversation,
            ))
        except (TypeError, ValueError, KeyError) as exc:
            raise EvaluationDataError(f"Evaluation CSV record {number} has invalid metadata or gold label") from exc
    return EvaluationDataset(dataset_id, tuple(records), {"candidate_csv": hashlib.sha256(payload).hexdigest()},
                             len(rows), candidate_path=Path(path).resolve())


def _canonical_sha256(payload) -> str:
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True,
                                    separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()


def candidate_source_sha256(dataset: EvaluationDataset) -> str:
    if not isinstance(dataset.source_sha256, Mapping) or set(dataset.source_sha256) != {"candidate_csv"}:
        raise EvaluationDataError("A candidate CSV byte snapshot is required")
    return _digest(dataset.source_sha256["candidate_csv"])


def candidate_fingerprint(dataset: EvaluationDataset) -> str:
    """Versioned canonical identity; paths, timestamps and platform are excluded.

    Records stay in prepared order. Raw-turn hashes additionally catch changes
    that NFC/whitespace normalization would erase. No private payload is emitted.
    """
    source = candidate_source_sha256(dataset)
    dataset_id = _string(dataset.dataset_id, opaque=True)
    if dataset_id != dataset.dataset_id or not dataset.records \
            or dataset.source_count != len(dataset.records) or dataset.excluded_count != 0:
        raise EvaluationDataError("Candidate dataset shape is inconsistent")
    rows = []
    for number, record in enumerate(dataset.records, 1):
        if record.partition != "test" or record.label not in EMOTION_LABELS \
                or not isinstance(record.conversation, ConversationInput):
            raise EvaluationDataError("Candidate records are not complete test conversations")
        text_digest = aigent_text_sha256(record.conversation)
        if record.text_sha256 != text_digest:
            raise EvaluationDataError("Candidate conversation and stored content digest disagree")
        rows.append({"prepared_row_number": number, "official_split": _string(record.official_split),
                     "profile_id": _string(record.profile_id), "talk_id": _string(record.talk_id),
                     "partition": record.partition, "label": record.label, "text_sha256": text_digest,
                     "raw_turns_sha256": _canonical_sha256([
                         record.conversation.hs01, record.conversation.hs02, record.conversation.hs03])})
    return _canonical_sha256({"fingerprint_version": CANDIDATE_FINGERPRINT_VERSION,
                              "candidate_source_sha256": source, "dataset_id": dataset_id,
                              "label_set_version": LABEL_SET_VERSION, "records": rows})


def _verify_candidate_file_snapshot(dataset: EvaluationDataset) -> None:
    if dataset.candidate_path is None or sha256_file(dataset.candidate_path) != candidate_source_sha256(dataset):
        raise EvaluationDataError("Candidate CSV changed or its file snapshot is unavailable")


def validate_independent_test_gate(dataset: EvaluationDataset, gate: Mapping | None,
                                  binding: Mapping) -> None:
    """Fail closed before backend loading/access; repeat at the inference boundary."""
    if not isinstance(gate, Mapping) or gate.get("eligible_under_declared_history") is not True:
        raise EvaluationDataError("Independent test eligibility has not been cleared")
    source = candidate_source_sha256(dataset)
    fingerprint = candidate_fingerprint(dataset)
    if gate.get("candidate_dataset_id") != dataset.dataset_id \
            or gate.get("candidate_source_sha256") != source \
            or gate.get("candidate_fingerprint") != fingerprint \
            or gate.get("label_set_version") != LABEL_SET_VERSION \
            or gate.get("fingerprint_version") != CANDIDATE_FINGERPRINT_VERSION:
        raise EvaluationDataError("Independent test gate does not match the candidate dataset")
    reference = gate.get("reference_binding")
    if not isinstance(reference, Mapping):
        raise EvaluationDataError("Independent test gate reference binding is missing or invalid")
    for key in ("run_fingerprint", "split_assignment_sha256", "reference_weights_sha256"):
        if not isinstance(binding.get(key), str) or not _HEX.fullmatch(binding[key]) \
                or reference.get(key) != binding[key]:
            raise EvaluationDataError("Independent test gate does not match the reference binding")
    _verify_candidate_file_snapshot(dataset)


def _assignment_balance(records: Sequence[EvaluationRecord]) -> float:
    """Aigent group_split._candidate_score, with a stable label iteration order."""
    total = len(records)
    overall = Counter(r.label for r in records)
    score = 0.0
    for partition, target in zip(PARTITIONS, (0.8, 0.1, 0.1)):
        selected = [r for r in records if r.partition == partition]
        counts = Counter(r.label for r in selected)
        score += abs(len(selected) / total - target)
        score += sum(abs(counts[label] / len(selected) - overall[label] / total)
                     for label in EMOTION_LABELS if label in overall)
        if target < 0.8:
            score += len(set(overall) - set(counts)) * 0.05
    return round(score, 12)


def load_split_assignment(path: str | Path) -> SplitAssignment:
    data, digest = _json(path)
    if not isinstance(data, dict) or type(data.get("version")) is not int or data["version"] != 2 \
            or data.get("private") is not True or data.get("shareable") is not False \
            or data.get("contains_source_identifiers") is not True \
            or data.get("label_set_version") != LABEL_SET_VERSION:
        raise EvaluationDataError("Expected the private Aigent v2 split assignment")
    if set(data) != {"version", "private", "contains_source_identifiers", "shareable", "label_set_version",
                     "random_state", "candidate_count", "candidate_seed", "balance_score",
                     "evaluated_candidate_count", "fallback_used", "records"}:
        raise EvaluationDataError("Private split assignment metadata fields are invalid")
    rows = data.get("records")
    if not isinstance(rows, list) or not rows:
        raise EvaluationDataError("Split assignment must contain records")
    for key in ("random_state", "candidate_count", "candidate_seed", "evaluated_candidate_count"):
        if type(data.get(key)) is not int or (key in ("candidate_count", "evaluated_candidate_count") and data[key] < 1):
            raise EvaluationDataError("Split assignment selection parameters are invalid")
    balance = data["balance_score"]
    if type(balance) not in (int, float) or not math.isfinite(balance) or balance < 0 \
            or type(data["fallback_used"]) is not bool:
        raise EvaluationDataError("Split balance score or fallback flag is invalid")
    # These relationships follow the fixed group_split.py search bounds.
    initial_limit = min(max(data["candidate_count"], 200), 1000)
    evaluated = 1000 if data["fallback_used"] else initial_limit
    start_offset = initial_limit if data["fallback_used"] else 0
    if data["evaluated_candidate_count"] != evaluated \
            or (data["fallback_used"] and initial_limit == 1000) \
            or not data["random_state"] + start_offset <= data["candidate_seed"] < data["random_state"] + evaluated:
        raise EvaluationDataError("Split search metadata is contradictory")
    records = []
    for row in rows:
        if not isinstance(row, dict) or set(row) != {
            "official_split", "profile_id", "talk_id", "label", "text_sha256", "partition"}:
            raise EvaluationDataError("Invalid split record schema")
        if row["official_split"] not in OFFICIAL_SPLITS or row["partition"] not in PARTITIONS \
                or row["label"] not in EMOTION_LABELS:
            raise EvaluationDataError("Invalid split origin, partition, or label")
        records.append(EvaluationRecord(row["official_split"], _string(row["profile_id"]),
                                         _string(row["talk_id"]), row["label"],
                                         _digest(row["text_sha256"]), row["partition"]))
    if len({r.key for r in records}) != len(records) or set(r.partition for r in records) != set(PARTITIONS):
        raise EvaluationDataError("Split assignment keys are duplicated or partitions are incomplete")
    if not math.isclose(float(balance), _assignment_balance(records), rel_tol=0, abs_tol=1e-12):
        raise EvaluationDataError("Split balance score does not match its membership")
    return SplitAssignment(tuple(records), digest, data["random_state"], data["candidate_count"],
                           data["candidate_seed"], float(balance), data["evaluated_candidate_count"], data["fallback_used"])


def exact_split_sha256(assignment: SplitAssignment) -> str:
    """Canonical algorithm of Aigent train_transformer_baseline._exact_split_fingerprint."""
    rows = []
    for partition in PARTITIONS:
        group = sorted((r for r in assignment.records if r.partition == partition),
                       key=lambda r: (r.official_split, r.profile_id, r.talk_id, r.label))
        for r in group:
            rows.append({"partition": partition, "official_split": r.official_split,
                         "profile_id": r.profile_id, "talk_id": r.talk_id,
                         "label": r.label, "text_sha256": r.text_sha256})
    return hashlib.sha256(json.dumps(rows, ensure_ascii=False, sort_keys=True,
                                    separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()


def verify_model_binding(assignment: SplitAssignment, trainer_state: str | Path,
                         model_config: str | Path) -> dict:
    state, state_sha = _json(trainer_state)
    config, config_sha = _json(model_config)
    if not isinstance(state, dict) or not isinstance(config, dict):
        raise EvaluationDataError("Training provenance and config must be objects")
    provenance = state.get("checkpoint_provenance")
    if not isinstance(provenance, dict) or provenance.get("exact_split_sha256") != exact_split_sha256(assignment):
        raise EvaluationDataError("Private split does not match checkpoint provenance")
    canonical = json.dumps(provenance, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    fingerprint = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    if config.get("remind_run_fingerprint") != fingerprint \
            or config.get("remind_label_set_version") != LABEL_SET_VERSION \
            or config.get("id2label") != {str(i): label for i, label in enumerate(EMOTION_LABELS)} \
            or config.get("label2id") != {label: i for i, label in enumerate(EMOTION_LABELS)} \
            or provenance.get("label_set_version") != LABEL_SET_VERSION \
            or provenance.get("ordered_labels") != list(EMOTION_LABELS) \
            or provenance.get("model_version") != config.get("remind_model_version"):
        raise EvaluationDataError("Checkpoint provenance does not match model config or taxonomy")
    if provenance.get("split_random_state") != assignment.random_state:
        raise EvaluationDataError("Split seed differs from checkpoint provenance")
    selection = {key: getattr(assignment, key) for key in (
        "random_state", "candidate_count", "candidate_seed", "balance_score", "evaluated_candidate_count", "fallback_used")}
    # Only compare optional fields actually recorded; do not invent required provenance fields.
    for recorded in (state, provenance):
        for key, expected in selection.items():
            if key not in recorded:
                continue
            value = recorded[key]
            matches = (type(value) in (int, float) and math.isfinite(value)
                       and math.isclose(value, expected, rel_tol=0, abs_tol=1e-12)) if key == "balance_score" \
                else type(value) is type(expected) and value == expected
            if not matches:
                raise EvaluationDataError("Recorded split selection metadata contradicts the assignment")
    if provenance.get("annotation_revision") is not None:
        raise EvaluationDataError("Reviewed annotation overlays require a separate preparation adapter")
    weights = Path(model_config).parent / "model.safetensors"
    return {"status": "metadata_binding_matched", "run_fingerprint": fingerprint,
            "dataset_id": _string(provenance.get("dataset_release_id"), opaque=True),
            "split_assignment_sha256": assignment.file_sha256,
            "trainer_state_sha256": state_sha, "model_config_sha256": config_sha,
            "reference_weights_sha256": sha256_file(weights) if weights.is_file() else None,
            "split_parameters": selection,
            "raw_source_verified": False, "independence_verified": False}


def apply_split_assignment(dataset: EvaluationDataset, assignment: SplitAssignment) -> EvaluationDataset:
    indexed = {record.key: record for record in dataset.records}
    expected = {record.key: record for record in assignment.records}
    if len(indexed) != len(dataset.records) or indexed.keys() != expected.keys():
        raise EvaluationDataError("Raw prepared source does not exactly cover the private split")
    if any(indexed[key].label != value.label for key, value in expected.items()):
        raise EvaluationDataError("Prepared gold labels differ from the private split")
    # Preserve source order; do not silently deduplicate or generate new membership.
    records = tuple(replace(r, partition=expected[r.key].partition) for r in dataset.records)
    return replace(dataset, records=records)


def _text_key(record: EvaluationRecord):
    if record.conversation is None:
        return None
    return _fold(" [TURN] ".join(_normalize(t) for t in record.conversation.turns))


def _turns(records: Sequence[EvaluationRecord]) -> set[str] | None:
    if any(r.conversation is None for r in records):
        return None
    return {_fold(turn) for r in records for turn in r.conversation.turns}


def overlap_counts(left: Sequence[EvaluationRecord], right: Sequence[EvaluationRecord]) -> dict:
    have_text = all(r.conversation is not None for r in (*left, *right))
    return {
        "profile_ids": len({r.profile_id for r in left} & {r.profile_id for r in right}),
        "conversation_keys": len({(r.profile_id, r.talk_id) for r in left} & {(r.profile_id, r.talk_id) for r in right}),
        "raw_talk_ids_advisory": len({r.talk_id for r in left} & {r.talk_id for r in right}),
        "aigent_text_sha256": len({r.text_sha256 for r in left} & {r.text_sha256 for r in right}),
        "normalized_dialogues": len({_text_key(r) for r in left} & {_text_key(r) for r in right}) if have_text else None,
        "normalized_utterances": len(_turns(left) & _turns(right)) if have_text else None,
    }


def dataset_audit(dataset: EvaluationDataset) -> dict:
    partitions = {}
    pairs = {}
    for name in PARTITIONS:
        records = tuple(r for r in dataset.records if r.partition == name)
        partitions[name] = {"records": len(records), "profiles": len({r.profile_id for r in records}),
                            "labels": {label: sum(r.label == label for r in records) for label in EMOTION_LABELS},
                            "official_sources": dict(Counter(r.official_split for r in records)),
                            "duplicate_conversation_keys": len(records) - len({(r.profile_id, r.talk_id) for r in records}),
                            "duplicate_text_digests": len(records) - len({r.text_sha256 for r in records})}
    for i, left in enumerate(PARTITIONS):
        for right in PARTITIONS[i + 1:]:
            pairs[f"{left}_vs_{right}"] = overlap_counts(
                tuple(r for r in dataset.records if r.partition == left),
                tuple(r for r in dataset.records if r.partition == right))
    return {"dataset_id": dataset.dataset_id, "source_records": dataset.source_count,
            "prepared_records": len(dataset.records), "excluded_records": dataset.excluded_count,
            "source_sha256": dict(dataset.source_sha256), "label_set_version": LABEL_SET_VERSION,
            "partitions": partitions, "overlap_counts": pairs,
            "independence_verified": False, "text_or_record_identifiers_in_report": False}


def independent_test_gate(candidate: EvaluationDataset, reference: EvaluationDataset,
                          provenance_path: str | Path, binding: Mapping) -> dict:
    """Mechanical overlap gate plus explicit human-supplied history attestation.

    Passing is eligibility under declared history, never proof of an unseen
    training/selection history. No default assumption converts unknown to no.
    """
    provenance, digest = _json(provenance_path)
    if not isinstance(provenance, dict):
        raise EvaluationDataError("Candidate provenance must be an object")
    expected = {"used_for_training", "used_for_model_selection", "used_for_threshold_tuning", "previously_evaluated"}
    reasons = []
    source = None
    fingerprint = None
    try:
        source = candidate_source_sha256(candidate)
        fingerprint = candidate_fingerprint(candidate)
        _verify_candidate_file_snapshot(candidate)
    except EvaluationDataError:
        reasons.append("candidate_snapshot_or_prepared_records_invalid")
    supplied_source = provenance.get("candidate_source_sha256")
    if not isinstance(supplied_source, str) or not _HEX.fullmatch(supplied_source) \
            or source is None or supplied_source != source:
        reasons.append("candidate_source_sha256_missing_invalid_or_mismatched")
    if provenance.get("purpose") != "independent_test" or provenance.get("dataset_id") != candidate.dataset_id \
            or provenance.get("label_set_version") != LABEL_SET_VERSION:
        reasons.append("candidate_provenance_mismatch")
    if reference.dataset_id != binding.get("dataset_id"):
        reasons.append("reference_dataset_mismatch")
    if provenance.get("reference_model_run_fingerprint") != binding.get("run_fingerprint") \
            or provenance.get("reference_inventory_sha256") != binding.get("split_assignment_sha256"):
        reasons.append("reference_inventory_not_bound_to_model")
    if provenance.get("local_use_permission") != "confirmed" or not isinstance(provenance.get("source_reference"), str) \
            or not provenance["source_reference"].strip():
        reasons.append("source_or_local_permission_unreviewed")
    if not isinstance(provenance.get("history_evidence"), str) or not provenance["history_evidence"].strip():
        reasons.append("history_evidence_missing")
    if any(provenance.get(key) is not False for key in expected):
        reasons.append("training_selection_or_prior_test_use_not_cleared")
    if binding.get("raw_source_verified") is not True:
        reasons.append("reference_raw_source_not_verified")
    overlaps = overlap_counts(candidate.records, reference.records)
    if any(overlaps[name] is None or overlaps[name] > 0 for name in (
        "profile_ids", "conversation_keys", "aigent_text_sha256", "normalized_dialogues", "normalized_utterances")):
        reasons.append("reference_overlap_or_unchecked_text")
    if len({r.text_sha256 for r in candidate.records}) != len(candidate.records) \
            or len({_text_key(r) for r in candidate.records}) != len(candidate.records) \
            or len({(r.profile_id, r.talk_id) for r in candidate.records}) != len(candidate.records):
        reasons.append("duplicate_candidate_dialogues")
    if {r.label for r in candidate.records} != set(EMOTION_LABELS):
        reasons.append("candidate_missing_classes")
    return {"eligible_under_declared_history": not reasons, "blocking_reasons": reasons,
            "candidate_dataset_id": candidate.dataset_id if isinstance(candidate.dataset_id, str)
            and _OPAQUE.fullmatch(candidate.dataset_id) else None,
            "candidate_source_sha256": source, "candidate_fingerprint": fingerprint,
            "label_set_version": LABEL_SET_VERSION, "fingerprint_version": CANDIDATE_FINGERPRINT_VERSION,
            "reference_binding": {key: binding[key] if isinstance(binding.get(key), str)
                                  and _HEX.fullmatch(binding[key]) else None for key in (
                "run_fingerprint", "split_assignment_sha256", "reference_weights_sha256")},
            "history_verification": "human_attested_not_independently_proven",
            "independence_verified": False, "overlap_counts": overlaps,
            "candidate_provenance_sha256": digest}
