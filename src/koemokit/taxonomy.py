"""Explicit, optional Aigent taxonomy-v2 inference; importing never loads a model."""
from __future__ import annotations

from collections.abc import Mapping
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import re
import threading
import unicodedata

from .predictors import validate_conversation
from .schema import ConversationInput, EMOTION_LABELS, LABEL_SET_VERSION, Prediction

DEFAULT_MODEL_ID = "edgar1019/aigent-emotion-taxonomy-v2"
DEFAULT_REVISION = "3b54fc9fd521f7fc92f58e814368b35477847554"
MAX_LENGTH = 128
PREPROCESSING_VERSION = "aigent-5b67b78-nfc-whitespace-sep-128"


class TaxonomyLoadError(RuntimeError):
    """The configured real model could not be loaded; no Mock fallback occurs."""


class TaxonomyInferenceError(RuntimeError):
    """Inference failed or produced an invalid six-class output."""


def conversation_model_text(conversation: ConversationInput, sep_token: str) -> str:
    """Match Aigent transformer_inference_text using original turn boundaries."""
    validate_conversation(conversation)
    if not isinstance(sep_token, str) or not sep_token.strip():
        raise ValueError("The tokenizer must provide a non-empty separator token")
    turns = [re.sub(r"\s+", " ", unicodedata.normalize("NFC", turn).strip())
             for turn in conversation.turns]
    return f" {sep_token.strip()} ".join(turns)


def _validate_config(config) -> None:
    expected = dict(enumerate(EMOTION_LABELS))
    raw = getattr(config, "id2label", None)
    if not isinstance(raw, Mapping) or len(raw) != 6 or any(
        type(key) not in (int, str) or str(key) not in {str(i) for i in range(6)}
        for key in raw
    ):
        raise TaxonomyLoadError("Invalid taxonomy id2label mapping")
    if {int(k): v for k, v in raw.items()} != expected:
        raise TaxonomyLoadError("Taxonomy labels or their ID order do not match")
    reverse = getattr(config, "label2id", None)
    if not isinstance(reverse, Mapping) or reverse != {v: k for k, v in expected.items()} \
            or any(type(value) is not int for value in reverse.values()):
        raise TaxonomyLoadError("Invalid taxonomy label2id mapping")
    if type(config.num_labels) is not int or config.num_labels != 6:
        raise TaxonomyLoadError("The taxonomy model must have six labels")
    if getattr(config, "model_type", None) != "roberta" \
            or getattr(config, "architectures", None) != ["RobertaForSequenceClassification"] \
            or getattr(config, "problem_type", None) != "single_label_classification" \
            or getattr(config, "remind_label_set_version", None) != LABEL_SET_VERSION:
        raise TaxonomyLoadError("Model config is not a taxonomy-v2 single-label RoBERTa")
    version = getattr(config, "remind_model_version", None)
    if not isinstance(version, str) or not version.strip() or version != version.strip() \
            or any(c in version for c in "\x00\r\n"):
        raise TaxonomyLoadError("Model config must provide remind_model_version")
    fingerprint = getattr(config, "remind_run_fingerprint", None)
    if fingerprint is not None and (not isinstance(fingerprint, str)
                                   or re.fullmatch(r"[0-9a-f]{64}", fingerprint) is None):
        raise TaxonomyLoadError("Invalid training run fingerprint")


def _validate_sidecars(root: Path) -> dict[str, dict]:
    """Check training metadata when supplied in a local artifact root."""
    sidecars = {}
    for name in ("run_config.json", "label_classes.json"):
        path = root / name
        if not path.exists():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise TaxonomyLoadError("Invalid local taxonomy metadata JSON") from exc
        if not isinstance(data, dict) or data.get("label_set_version") != LABEL_SET_VERSION:
            raise TaxonomyLoadError("Local metadata has an incompatible label version")
        if name == "run_config.json":
            if data.get("max_length") != MAX_LENGTH or data.get("num_labels") != 6 \
                    or data.get("label_level") != "coarse-v2":
                raise TaxonomyLoadError("Training metadata conflicts with the 128-token contract")
        elif data.get("classes") != list(EMOTION_LABELS) \
                or data.get("id2label") != {str(i): v for i, v in enumerate(EMOTION_LABELS)} \
                or data.get("label2id") != {v: i for i, v in enumerate(EMOTION_LABELS)}:
            raise TaxonomyLoadError("Local label classes conflict with the six-label contract")
        sidecars[name] = data
    return sidecars


def _local_weights_sha256(model_dir: Path) -> str:
    """Identify local weights when an Aigent run fingerprint is unavailable."""
    files = sorted(path for path in model_dir.glob("*.safetensors") if path.is_file())
    if not files:
        raise TaxonomyLoadError("Local model without a run fingerprint requires safetensors weights")
    digest = hashlib.sha256()
    try:
        for path in files:
            digest.update(path.name.encode("utf-8"))
            digest.update(b"\x00")
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
    except OSError as exc:
        raise TaxonomyLoadError("Could not identify local safetensors weights") from exc
    return digest.hexdigest()


class TaxonomyPredictor:
    """ConversationPredictor with explicit load(), eval(), and inference_mode().

    Accept a Hub ID, a flat local directory, or an Aigent root containing
    model/ and tokenizer/. No downloads, imports of ML libraries, or inference
    occur in the constructor. Use the factory for an already-loaded instance.
    """

    def __init__(self, model_name_or_path: str | Path = DEFAULT_MODEL_ID, *,
                 revision: str | None = None, device: str = "cpu",
                 local_files_only: bool = False, source_kind: str = "auto") -> None:
        if not isinstance(model_name_or_path, (str, Path)) or not str(model_name_or_path).strip():
            raise ValueError("Provide a Hub model ID or local model directory")
        if revision is not None and (not isinstance(revision, str) or not revision.strip()):
            raise ValueError("revision must be a non-empty string or None")
        if device not in ("cpu", "cuda", "mps"):
            raise ValueError("device must be cpu, cuda, or mps")
        if type(local_files_only) is not bool:
            raise TypeError("local_files_only must be bool")
        if source_kind not in ("auto", "local", "hub"):
            raise ValueError("source_kind must be auto, local, or hub")
        self._source = str(model_name_or_path)
        self._revision = revision or (DEFAULT_REVISION if self._source == DEFAULT_MODEL_ID else None)
        self._device = device
        self._local_only = local_files_only
        self._source_kind = source_kind
        self._explicit_path = isinstance(model_name_or_path, Path)
        self._model = self._tokenizer = self._torch = None
        self._metadata: dict[str, object] = {}
        self._lock = threading.RLock()

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def metadata(self) -> dict[str, object]:
        """Return provenance without credentials, source conversations, or weights."""
        with self._lock:
            return dict(self._metadata)

    def load(self) -> TaxonomyPredictor:
        """Load validated safetensors explicitly; failed loads leave no ready model."""
        with self._lock:
            if self.is_loaded:
                return self
            root = Path(self._source).expanduser()
            local = root.is_dir() if self._source_kind == "auto" else self._source_kind == "local"
            if local and not root.is_dir():
                raise TaxonomyLoadError("The local model directory does not exist")
            looks_like_local_path = (self._explicit_path or root.is_absolute()
                                     or self._source.startswith((".", "~")) or "\\" in self._source)
            if not local and looks_like_local_path:
                if self._source_kind == "hub":
                    raise TaxonomyLoadError("Hub source cannot be a local filesystem path")
                raise TaxonomyLoadError("The local model directory does not exist")
            if local and self._revision is not None:
                raise TaxonomyLoadError("revision applies to Hub IDs, not local artifacts")
            model_source = root / "model" if local and (root / "model").is_dir() else root
            tokenizer_source = root / "tokenizer" if local and (root / "tokenizer").is_dir() else model_source
            sidecars = _validate_sidecars(root) if local else {}
            try:
                torch = importlib.import_module("torch")
                transformers = importlib.import_module("transformers")
            except ImportError as exc:
                raise TaxonomyLoadError('Install optional dependencies: pip install "koemokit[model]"') from exc
            if self._device == "cuda" and not torch.cuda.is_available():
                raise TaxonomyLoadError("CUDA was requested but is unavailable")
            if self._device == "mps" and not (
                getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()
            ):
                raise TaxonomyLoadError("MPS was requested but is unavailable")
            options = {"local_files_only": local or self._local_only, "trust_remote_code": False}
            if not local and self._revision is not None:
                options["revision"] = self._revision
            source = str(model_source) if local else self._source
            try:
                config = transformers.AutoConfig.from_pretrained(source, **options)
                _validate_config(config)
                run = sidecars.get("run_config.json", {})
                for field, config_field in (("model_version", "remind_model_version"),
                                            ("run_fingerprint", "remind_run_fingerprint")):
                    if field in run and run[field] != getattr(config, config_field, None):
                        raise TaxonomyLoadError("Training metadata and model config disagree")
                if "input_fields" in run and run["input_fields"] != [
                    "$.talk.content.HS01", "$.talk.content.HS02", "$.talk.content.HS03",
                ]:
                    raise TaxonomyLoadError("Training input fields do not match HS01/HS02/HS03")
                # Pin tokenizer and weights to the config's resolved Hub commit.
                resolved = getattr(config, "_commit_hash", None)
                if not local and resolved:
                    options["revision"] = resolved
                tokenizer = transformers.AutoTokenizer.from_pretrained(
                    str(tokenizer_source) if local else source, **options,
                )
                separator = getattr(tokenizer, "sep_token", None)
                if not isinstance(separator, str) or not separator.strip():
                    raise TaxonomyLoadError("The saved tokenizer has no separator token")
                if getattr(tokenizer, "truncation_side", None) != "right" \
                        or getattr(tokenizer, "padding_side", None) != "right":
                    raise TaxonomyLoadError("The saved tokenizer must use right truncation and padding")
                model, loading = transformers.AutoModelForSequenceClassification.from_pretrained(
                    source, config=config, use_safetensors=True, output_loading_info=True, **options,
                )
                if any(loading.get(name) for name in (
                    "missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs",
                )):
                    raise TaxonomyLoadError("Model weights do not completely match the configured classifier")
                _validate_config(model.config)
                model.to(self._device)
                model.eval()
                weights_sha256 = (_local_weights_sha256(model_source)
                                  if local and not getattr(config, "remind_run_fingerprint", None)
                                  else None)
            except TaxonomyLoadError:
                raise
            except Exception as exc:
                raise TaxonomyLoadError(
                    "Could not load taxonomy model/tokenizer. Check access, revision, local files, and dependencies."
                ) from exc
            self._metadata = {
                "source": self._source, "source_kind": "local" if local else "hub",
                "revision": None if local else resolved or self._revision,
                "weights_sha256": weights_sha256,
                "model_version": config.remind_model_version,
                "run_fingerprint": getattr(config, "remind_run_fingerprint", None),
                "label_set_version": LABEL_SET_VERSION, "preprocessing_version": PREPROCESSING_VERSION,
                "max_length": MAX_LENGTH, "device": self._device,
                "torch_version": torch.__version__, "transformers_version": transformers.__version__,
            }
            self._torch, self._tokenizer, self._model = torch, tokenizer, model
            return self

    def predict_conversation(self, conversation: ConversationInput) -> Prediction:
        validate_conversation(conversation)
        with self._lock:
            if not self.is_loaded:
                raise TaxonomyInferenceError("Call load() before real-model inference")
            text = conversation_model_text(conversation, self._tokenizer.sep_token)
            try:
                encoded = self._tokenizer([text], truncation=True, max_length=MAX_LENGTH,
                                          padding=True, return_tensors="pt")
                moved = {name: value.to(self._device) for name, value in encoded.items()}
                with self._torch.inference_mode():
                    logits = self._model(**moved).logits
                    if tuple(logits.shape) != (1, 6) or not self._torch.isfinite(logits).all().item():
                        raise TaxonomyInferenceError("Expected six finite taxonomy logits")
                    probabilities = self._torch.softmax(logits, dim=-1).detach().cpu().tolist()[0]
                if any(not math.isfinite(value) or not 0 <= value <= 1 for value in probabilities):
                    raise TaxonomyInferenceError("Invalid taxonomy probabilities")
            except TaxonomyInferenceError:
                raise
            except Exception as exc:
                raise TaxonomyInferenceError("Taxonomy inference failed; no replacement model was used") from exc
            winner = max(range(6), key=probabilities.__getitem__)
            identity = (self._metadata["revision"] or self._metadata["run_fingerprint"]
                        or (f"sha256:{self._metadata['weights_sha256']}"
                            if self._metadata["weights_sha256"] else None))
            model_id = self._metadata["model_version"] + (f"@{identity}" if identity else "")
            return Prediction(text=conversation.text, label=EMOTION_LABELS[winner],
                              confidence=probabilities[winner], model_id=model_id,
                              is_mock=False, label_set_version=LABEL_SET_VERSION)


def create_taxonomy_predictor() -> TaxonomyPredictor:
    """No-argument CSV/CLI/web factory, configured only by trusted server env."""
    local = os.environ.get("KOEMOKIT_LOCAL_FILES_ONLY", "false").lower()
    if local not in ("true", "false"):
        raise ValueError("KOEMOKIT_LOCAL_FILES_ONLY must be true or false")
    return TaxonomyPredictor(
        os.environ.get("KOEMOKIT_MODEL_PATH", DEFAULT_MODEL_ID),
        revision=os.environ.get("KOEMOKIT_MODEL_REVISION"),
        device=os.environ.get("KOEMOKIT_MODEL_DEVICE", "cpu"), local_files_only=local == "true",
        source_kind=os.environ.get("KOEMOKIT_MODEL_SOURCE", "auto"),
    ).load()
