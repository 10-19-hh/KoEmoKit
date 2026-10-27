"""KoEmoKit package."""

from .api import predict, predict_batch
from .predictors import EmotionPredictor, MockPredictor
from .schema import EMOTION_LABELS, LABEL_SET_VERSION, Prediction

__version__ = "0.1.0"

__all__ = [
    "EMOTION_LABELS", "LABEL_SET_VERSION", "EmotionPredictor", "MockPredictor",
    "Prediction", "predict", "predict_batch",
]

