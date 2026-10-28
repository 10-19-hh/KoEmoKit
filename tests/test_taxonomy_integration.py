"""Real library/checkpoint I/O; tiny random fixtures are not trained-model evidence."""
from dataclasses import asdict
from io import BytesIO
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from koemokit import ConversationInput, predict_conversations
from koemokit.schema import EMOTION_LABELS, LABEL_SET_VERSION
from koemokit.taxonomy import TaxonomyLoadError, TaxonomyPredictor, create_taxonomy_predictor
from koemokit.dialogue_batch import read_dialogue_results_csv
from koemokit.web_workflow import analyze_dialogue_upload, load_conversation_predictor

ROOT = Path(__file__).resolve().parents[1]
FACTORY = "koemokit.taxonomy:create_taxonomy_predictor"


@pytest.fixture
def tiny_artifact(tmp_path):
    torch = pytest.importorskip("torch", reason="Install .[model] for checkpoint integration tests")
    transformers = pytest.importorskip("transformers", reason="Install .[model] for checkpoint integration tests")
    artifact = tmp_path / "tiny"
    artifact.mkdir()
    vocab = artifact / "vocab.txt"
    vocab.write_text("\n".join(["[CLS]", "[PAD]", "[SEP]", "[UNK]", "[MASK]",
                                "가", "나", "다", "라", "마", "바", "."]), encoding="utf-8")
    tokenizer = transformers.BertTokenizerFast(vocab_file=str(vocab), do_lower_case=False,
                                              bos_token="[CLS]", eos_token="[SEP]")
    tokenizer.save_pretrained(artifact / "tokenizer")
    config = transformers.RobertaConfig(
        vocab_size=12, hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
        intermediate_size=24, max_position_embeddings=130, type_vocab_size=1,
        pad_token_id=1, bos_token_id=0, eos_token_id=2, num_labels=6,
        id2label=dict(enumerate(EMOTION_LABELS)), label2id={v: i for i, v in enumerate(EMOTION_LABELS)},
        problem_type="single_label_classification", remind_label_set_version=LABEL_SET_VERSION,
        remind_model_version="random-integration-fixture", remind_run_fingerprint="f" * 64,
    )
    with torch.random.fork_rng():
        torch.manual_seed(42)
        model = transformers.RobertaForSequenceClassification(config)
    model.save_pretrained(artifact / "model", safe_serialization=True)
    return artifact


def assert_reference_predictions(predictor):
    """Independent direct tokenizer/model path, with a literal expected input."""
    import torch
    items = [ConversationInput(" 가\n 나 ", "다\t라"), ConversationInput("가 나", "다 라", "마\n바")]
    expected_texts = ["가 나 [SEP] 다 라", "가 나 [SEP] 다 라 [SEP] 마 바"]
    for item, expected in zip(items, expected_texts):
        encoded = predictor._tokenizer([expected], truncation=True, max_length=128,
                                      padding=True, return_tensors="pt")
        with torch.inference_mode():
            values = torch.softmax(predictor._model(**encoded).logits, dim=-1)[0]
        actual = predictor.predict_conversation(item)
        assert actual.label == EMOTION_LABELS[int(values.argmax().item())]
        assert actual.confidence == pytest.approx(float(values.max().item()), abs=1e-7)
        assert actual.text == item.text and actual.is_mock is False
    # Exercise real tokenizer truncation and retained original echo on long turns.
    long_item = ConversationInput("가 " * 900, "나 " * 900, "다 " * 900)
    result = predictor.predict_conversation(long_item)
    assert result.text == long_item.text and len(result.text) > 2000
    assert len(predictor._tokenizer(
        "가 " * 900 + "[SEP] " + "나 " * 900 + "[SEP] " + "다 " * 900,
        truncation=True, max_length=128,
    )["input_ids"]) == 128


def test_saved_checkpoint_two_three_turns_and_128_token_truncation(tiny_artifact):
    predictor = TaxonomyPredictor(tiny_artifact).load()
    assert_reference_predictions(predictor)
    assert predictor._model.training is False


def assert_cli_and_web(artifact, monkeypatch, tmp_path):
    monkeypatch.setenv("KOEMOKIT_MODEL_PATH", str(artifact))
    monkeypatch.delenv("KOEMOKIT_MODEL_REVISION", raising=False)
    monkeypatch.setenv("KOEMOKIT_LOCAL_FILES_ONLY", "true")
    monkeypatch.setenv("KOEMOKIT_MODEL_DEVICE", "cpu")
    monkeypatch.setenv("OMP_NUM_THREADS", "2")
    monkeypatch.setenv("MKL_NUM_THREADS", "2")
    predictor = load_conversation_predictor(FACTORY)
    source = ROOT / "data/examples/sample_dialogues.csv"
    report = analyze_dialogue_upload(source.read_bytes(), predictor)
    assert len(report.results) == 3 and all(row["is_mock"] is False for row in report.results)
    assert read_dialogue_results_csv(BytesIO(report.csv_data)) == report.results
    assert json.loads(report.json_data) == {"results": report.results, "summary": report.summary}
    for extension, batch in (("csv", False), ("json", True)):
        output = tmp_path / f"results.{extension}"
        args = [sys.executable, "-m", "koemokit.csv_cli", "analyze", str(source),
                "--input-format", "dialogue", "--factory", FACTORY, "--output", str(output)]
        if batch:
            args += ["--batch", "--batch-size", "2"]
        completed = subprocess.run(args, capture_output=True, text=True, encoding="utf-8", timeout=180)
        assert completed.returncode == 0, completed.stderr
        results = read_dialogue_results_csv(output) if extension == "csv" else json.loads(output.read_bytes())["results"]
        assert results == report.results


def test_factory_real_checkpoint_cli_subprocess_and_web_downloads(tiny_artifact, monkeypatch, tmp_path):
    assert_cli_and_web(tiny_artifact, monkeypatch, tmp_path)


def test_missing_classifier_weights_are_rejected(tiny_artifact):
    from safetensors.torch import load_file, save_file
    weights = tiny_artifact / "model/model.safetensors"
    # Clone to release the memory-mapped source before rewriting on Windows.
    state = {name: value.clone() for name, value in load_file(weights).items()}
    del state["classifier.out_proj.weight"]
    save_file(state, weights, metadata={"format": "pt"})
    with pytest.raises(TaxonomyLoadError, match="weights"):
        TaxonomyPredictor(tiny_artifact).load()


@pytest.mark.skipif(not os.environ.get("KOEMOKIT_TEST_MODEL_PATH"),
                    reason="Trained weights not selected; set KOEMOKIT_TEST_MODEL_PATH explicitly")
def test_trained_local_model_reference_and_cli_web(monkeypatch, tmp_path, record_property):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    artifact = Path(os.environ["KOEMOKIT_TEST_MODEL_PATH"])
    predictor = TaxonomyPredictor(artifact).load()
    assert_reference_predictions(predictor)
    items = [ConversationInput("내일 발표가 있어.", "실수할까 봐 걱정돼."),
             ConversationInput("프로젝트를 끝냈어.", "마음이 가벼워.", "이제 좀 쉬려고.")]
    results = predict_conversations(items, predictor=predictor)
    assert all(result.is_mock is False and 0 <= result.confidence <= 1 for result in results)
    record_property("metadata", json.dumps(predictor.metadata, ensure_ascii=False))
    record_property("synthetic_predictions", json.dumps([asdict(r) for r in results], ensure_ascii=False))
    assert_cli_and_web(artifact, monkeypatch, tmp_path)
