"""Offline contract tests with controlled ML doubles; no learned weights here."""
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from koemokit import ConversationInput, predict_conversation, predict_conversations
from koemokit import taxonomy
from koemokit.taxonomy import (
    DEFAULT_MODEL_ID, DEFAULT_REVISION, TaxonomyInferenceError, TaxonomyLoadError,
    TaxonomyPredictor, conversation_model_text, create_taxonomy_predictor,
)
from koemokit.schema import EMOTION_LABELS, LABEL_SET_VERSION


def config():
    return SimpleNamespace(
        id2label=dict(enumerate(EMOTION_LABELS)), label2id={v: i for i, v in enumerate(EMOTION_LABELS)},
        num_labels=6, model_type="roberta", architectures=["RobertaForSequenceClassification"],
        problem_type="single_label_classification", remind_label_set_version=LABEL_SET_VERSION,
        remind_model_version="fixture-taxonomy", remind_run_fingerprint="a" * 64,
        _commit_hash="b" * 40,
    )


class Tensor:
    def __init__(self, values):
        self.values = values
        self.shape = (len(values), len(values[0]))

    def to(self, device):
        return self

    def detach(self):
        return self

    def cpu(self):
        return self

    def tolist(self):
        return self.values


@pytest.fixture
def backend(monkeypatch):
    from contextlib import nullcontext
    cfg = config()
    model = Mock(config=cfg)
    model.return_value = SimpleNamespace(logits=Tensor([[0, 1, 2, 3, 4, 5]]))
    tokenizer = Mock(sep_token="[SEP]", truncation_side="right", padding_side="right")
    tokenizer.return_value = {"input_ids": Tensor([[1, 2]])}
    transformers = SimpleNamespace(
        __version__="fixture", AutoConfig=SimpleNamespace(from_pretrained=Mock(return_value=cfg)),
        AutoTokenizer=SimpleNamespace(from_pretrained=Mock(return_value=tokenizer)),
        AutoModelForSequenceClassification=SimpleNamespace(from_pretrained=Mock(return_value=(model, {}))),
    )

    def softmax(tensor, dim):
        rows = []
        for row in tensor.values:
            exps = [math.exp(x - max(row)) for x in row]
            rows.append([x / sum(exps) for x in exps])
        return Tensor(rows)

    torch = SimpleNamespace(
        __version__="fixture", inference_mode=nullcontext, softmax=softmax,
        isfinite=lambda t: SimpleNamespace(all=lambda: SimpleNamespace(
            item=lambda: all(math.isfinite(x) for row in t.values for x in row))),
        cuda=SimpleNamespace(is_available=lambda: False), backends=SimpleNamespace(),
    )
    original = taxonomy.importlib.import_module
    monkeypatch.setattr(taxonomy.importlib, "import_module", lambda name: {
        "torch": torch, "transformers": transformers,
    }[name] if name in {"torch", "transformers"} else original(name))
    return SimpleNamespace(config=cfg, model=model, tokenizer=tokenizer,
                           transformers=transformers, torch=torch)


@pytest.mark.parametrize("third,expected", [
    (None, "가 나 [SEP] 다 라"), ("", "가 나 [SEP] 다 라"),
    (" \t\n", "가 나 [SEP] 다 라"), ("  마\n 바  ", "가 나 [SEP] 다 라 [SEP] 마 바"),
])
def test_aigent_preprocessing_golden_cases(third, expected):
    # Decomposed Hangul, NBSP, tabs/newlines: NFC then trim then collapse whitespace.
    item = ConversationInput("  가\u00a0\t나\n", "다\r\n 라 ", third)
    assert conversation_model_text(item, " [SEP] ") == expected
    assert item.hs01 == "  가\u00a0\t나\n"


def test_embedded_newline_is_not_a_turn_boundary():
    assert conversation_model_text(ConversationInput("가\n나", "다"), "</s>") == "가 나 </s> 다"


@pytest.mark.parametrize("separator", [None, "", " \t"])
def test_bad_separator(separator):
    with pytest.raises(ValueError):
        conversation_model_text(ConversationInput("가", "나"), separator)


def test_import_and_constructor_do_not_import_ml_or_load_weights():
    code = ("import sys; from koemokit.taxonomy import TaxonomyPredictor; "
            "p=TaxonomyPredictor(); assert not p.is_loaded; "
            "assert 'torch' not in sys.modules and 'transformers' not in sys.modules")
    subprocess.run([sys.executable, "-c", code], check=True, capture_output=True)


def test_explicit_load_is_idempotent_and_uses_saved_tokenizer(backend):
    predictor = TaxonomyPredictor()
    assert predictor.metadata == {}
    with pytest.raises(TaxonomyInferenceError, match="load"):
        predictor.predict_conversation(ConversationInput("가", "나"))
    assert predictor.load().load() is predictor
    backend.model.eval.assert_called_once()
    backend.model.to.assert_called_once_with("cpu")
    backend.transformers.AutoConfig.from_pretrained.assert_called_once_with(
        DEFAULT_MODEL_ID, local_files_only=False, trust_remote_code=False, revision=DEFAULT_REVISION,
    )
    options = backend.transformers.AutoModelForSequenceClassification.from_pretrained.call_args.kwargs
    assert options["revision"] == "b" * 40
    assert options["use_safetensors"] is True and options["output_loading_info"] is True
    assert options["trust_remote_code"] is False


@pytest.mark.parametrize("index", range(6))
def test_six_label_mapping_softmax_and_original_echo(backend, index):
    logits = [0] * 6
    logits[index] = 3
    backend.model.return_value.logits = Tensor([logits])
    predictor = TaxonomyPredictor().load()
    item = ConversationInput("  첫\n 발화 ", "둘째 발화", "셋째 발화")
    result = predict_conversation(item, predictor=predictor)
    assert result.text == item.text
    assert result.label == EMOTION_LABELS[index]
    assert result.confidence == pytest.approx(math.exp(3) / (math.exp(3) + 5))
    assert result.is_mock is False and result.label_set_version == LABEL_SET_VERSION
    assert result.model_id == "fixture-taxonomy@" + "b" * 40
    backend.tokenizer.assert_called_once_with(
        ["첫 발화 [SEP] 둘째 발화 [SEP] 셋째 발화"],
        truncation=True, max_length=128, padding=True, return_tensors="pt",
    )


def test_two_turn_and_blank_third_batch_keep_order_and_duplicates(backend):
    predictor = TaxonomyPredictor().load()
    items = [ConversationInput("하나", "둘"), ConversationInput("셋", "넷", "  ")]
    results = predict_conversations([*items, items[0]], predictor=predictor)
    assert [r.text for r in results] == [x.text for x in [*items, items[0]]]
    assert results[0] == results[2]
    assert backend.tokenizer.call_args_list[1].args[0] == ["셋 [SEP] 넷"]
    with pytest.raises(TypeError):
        predictor.predict_conversation("joined text")


@pytest.mark.parametrize("field,value", [
    ("id2label", {i: "LABEL_" + str(i) for i in range(6)}),
    ("id2label", {str(i): v for i, v in enumerate(reversed(EMOTION_LABELS))}),
    ("id2label", {False: EMOTION_LABELS[0], **dict(enumerate(EMOTION_LABELS[1:], 1))}),
    ("label2id", {v: str(i) for i, v in enumerate(EMOTION_LABELS)}),
    ("label2id", {v: False if i == 0 else i for i, v in enumerate(EMOTION_LABELS)}),
    ("num_labels", 5), ("problem_type", "multi_label_classification"),
    ("model_type", "bert"), ("architectures", ["RobertaModel"]),
    ("remind_label_set_version", "other"), ("remind_model_version", ""),
    ("remind_run_fingerprint", "bad"),
])
def test_invalid_config_fails_before_weights_load(backend, field, value):
    setattr(backend.config, field, value)
    predictor = TaxonomyPredictor()
    with pytest.raises(TaxonomyLoadError):
        predictor.load()
    assert not predictor.is_loaded and predictor.metadata == {}
    backend.transformers.AutoModelForSequenceClassification.from_pretrained.assert_not_called()


@pytest.mark.parametrize("field", ["missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"])
def test_partial_or_uninitialized_weights_are_not_accepted(backend, field):
    backend.transformers.AutoModelForSequenceClassification.from_pretrained.return_value = (
        backend.model, {field: ["classifier.weight"]},
    )
    with pytest.raises(TaxonomyLoadError, match="weights"):
        TaxonomyPredictor().load()


@pytest.mark.parametrize("stage", ["AutoConfig", "AutoTokenizer", "AutoModelForSequenceClassification"])
def test_access_or_loading_failure_is_safe_and_never_falls_back(backend, stage):
    error = OSError("private/token=DO_NOT_PRINT")
    getattr(backend.transformers, stage).from_pretrained.side_effect = error
    predictor = TaxonomyPredictor()
    with pytest.raises(TaxonomyLoadError) as caught:
        predictor.load()
    assert caught.value.__cause__ is error
    assert "DO_NOT_PRINT" not in str(caught.value)
    assert not predictor.is_loaded


def test_missing_optional_dependencies(monkeypatch):
    def missing(name):
        raise ImportError(name)
    monkeypatch.setattr(taxonomy.importlib, "import_module", missing)
    with pytest.raises(TaxonomyLoadError, match=r"koemokit\[model\]"):
        TaxonomyPredictor().load()


@pytest.mark.parametrize("device", ["cuda", "mps"])
def test_unavailable_explicit_device_is_not_replaced(backend, device):
    with pytest.raises(TaxonomyLoadError, match="unavailable"):
        TaxonomyPredictor(device=device).load()


@pytest.mark.parametrize("setting", ["sep_token", "truncation_side", "padding_side"])
def test_incompatible_tokenizer(backend, setting):
    setattr(backend.tokenizer, setting, "" if setting == "sep_token" else "left")
    with pytest.raises(TaxonomyLoadError):
        TaxonomyPredictor().load()


def test_local_split_and_flat_artifacts_are_offline(backend, tmp_path):
    (tmp_path / "model").mkdir()
    (tmp_path / "tokenizer").mkdir()
    predictor = TaxonomyPredictor(tmp_path).load()
    call = backend.transformers.AutoTokenizer.from_pretrained.call_args
    assert call.args == (str(tmp_path / "tokenizer"),)
    assert call.kwargs == {"local_files_only": True, "trust_remote_code": False}
    assert predictor.metadata["revision"] is None
    assert predictor.predict_conversation(ConversationInput("가", "나")).model_id.endswith("a" * 64)
    flat = tmp_path / "flat"
    flat.mkdir()
    TaxonomyPredictor(flat).load()
    assert backend.transformers.AutoTokenizer.from_pretrained.call_args.args == (str(flat),)


@pytest.mark.parametrize("filename,payload", [
    ("run_config.json", "not json"), ("run_config.json", "[]"),
    ("run_config.json", json.dumps({"label_set_version": LABEL_SET_VERSION, "max_length": 256})),
    ("label_classes.json", json.dumps({"label_set_version": LABEL_SET_VERSION, "classes": []})),
])
def test_local_sidecar_mismatch(backend, tmp_path, filename, payload):
    (tmp_path / filename).write_text(payload, encoding="utf-8")
    with pytest.raises(TaxonomyLoadError):
        TaxonomyPredictor(tmp_path).load()
    backend.transformers.AutoConfig.from_pretrained.assert_not_called()


def test_missing_local_path_and_local_revision_are_errors(backend, tmp_path):
    with pytest.raises(TaxonomyLoadError, match="does not exist"):
        TaxonomyPredictor(tmp_path / "missing").load()
    with pytest.raises(TaxonomyLoadError, match="revision"):
        TaxonomyPredictor(tmp_path, revision="main").load()


@pytest.mark.parametrize("field,value", [("run_fingerprint", "c" * 64),
                                         ("model_version", "wrong-version"),
                                         ("input_fields", ["text"])])
def test_training_sidecar_disagrees_with_model(backend, tmp_path, field, value):
    run = {"label_set_version": LABEL_SET_VERSION, "max_length": 128,
           "num_labels": 6, "label_level": "coarse-v2", field: value}
    (tmp_path / "run_config.json").write_text(json.dumps(run), encoding="utf-8")
    with pytest.raises(TaxonomyLoadError):
        TaxonomyPredictor(tmp_path).load()
    backend.transformers.AutoModelForSequenceClassification.from_pretrained.assert_not_called()


@pytest.mark.parametrize("values", [[[0] * 5], [[float("nan")] * 6], [[float("inf")] * 6], [[0] * 6] * 2])
def test_wrong_model_outputs(backend, values):
    backend.model.return_value.logits = Tensor(values)
    with pytest.raises(TaxonomyInferenceError):
        TaxonomyPredictor().load().predict_conversation(ConversationInput("가", "나"))


def test_inference_failure_and_metadata_copy(backend):
    predictor = TaxonomyPredictor().load()
    backend.model.side_effect = RuntimeError("backend failed")
    with pytest.raises(TaxonomyInferenceError) as caught:
        predictor.predict_conversation(ConversationInput("가", "나"))
    assert isinstance(caught.value.__cause__, RuntimeError)
    metadata = predictor.metadata
    metadata["max_length"] = 512
    assert predictor.metadata["max_length"] == 128


def test_no_argument_factory_uses_environment_and_is_web_compatible(backend, monkeypatch, tmp_path):
    from koemokit.web_workflow import analyze_dialogue_upload, load_conversation_predictor
    from koemokit.csv_io import csv_bytes
    monkeypatch.setenv("KOEMOKIT_MODEL_PATH", str(tmp_path))
    monkeypatch.delenv("KOEMOKIT_MODEL_REVISION", raising=False)
    monkeypatch.setenv("KOEMOKIT_LOCAL_FILES_ONLY", "true")
    predictor = load_conversation_predictor("koemokit.taxonomy:create_taxonomy_predictor")
    report = analyze_dialogue_upload(csv_bytes([{"id": "001", "hs01": "가", "hs02": "나"}]), predictor)
    assert report.results[0]["is_mock"] is False  # controlled ML double, not learned-model evidence
    assert report.results[0]["needs_review"] is None
    assert report.summary["total"] == 1


def test_explicit_local_source_rejects_missing_relative_directory(backend, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(TaxonomyLoadError, match="local model directory does not exist"):
        TaxonomyPredictor("models/taxonomy-v2", source_kind="local").load()
    backend.transformers.AutoConfig.from_pretrained.assert_not_called()


def test_explicit_hub_source_is_unambiguous(backend, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "team" / "model").mkdir(parents=True)
    result = TaxonomyPredictor("team/model", source_kind="hub").load()
    assert result.metadata["source_kind"] == "hub"
    assert backend.transformers.AutoConfig.from_pretrained.call_args.kwargs["local_files_only"] is False


def test_invalid_source_kind_is_rejected():
    with pytest.raises(ValueError, match="source_kind"):
        TaxonomyPredictor(source_kind="unknown")


def test_factory_selects_relative_local_directory_without_hub_fallback(backend, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "models" / "taxonomy-v2").mkdir(parents=True)
    monkeypatch.setenv("KOEMOKIT_MODEL_PATH", "models/taxonomy-v2")
    monkeypatch.setenv("KOEMOKIT_MODEL_SOURCE", "local")
    predictor = create_taxonomy_predictor()
    assert predictor.metadata["source_kind"] == "local"
    assert backend.transformers.AutoConfig.from_pretrained.call_args.args == (
        str(tmp_path / "models" / "taxonomy-v2"),
    )


def test_local_checkpoint_without_fingerprint_gets_weights_hash_identity(backend, tmp_path):
    content = b"synthetic test weights; not a trained model"
    (tmp_path / "model.safetensors").write_bytes(content)
    backend.config.remind_run_fingerprint = None
    result = TaxonomyPredictor(tmp_path).load()
    expected = hashlib.sha256(b"model.safetensors" + bytes([0]) + content).hexdigest()
    assert result.metadata["source_kind"] == "local"
    assert result.metadata["weights_sha256"] == expected
    assert result.predict_conversation(ConversationInput("가", "나")).model_id.endswith("sha256:" + expected)


def test_local_checkpoint_without_fingerprint_or_safetensors_fails(backend, tmp_path):
    backend.config.remind_run_fingerprint = None
    with pytest.raises(TaxonomyLoadError, match="requires safetensors weights"):
        TaxonomyPredictor(tmp_path).load()


def test_empty_or_invalid_factory_settings_are_errors(backend, monkeypatch):
    monkeypatch.setenv("KOEMOKIT_MODEL_PATH", "")
    with pytest.raises(ValueError):
        create_taxonomy_predictor()
    monkeypatch.setenv("KOEMOKIT_LOCAL_FILES_ONLY", "yes")
    with pytest.raises(ValueError):
        create_taxonomy_predictor()
