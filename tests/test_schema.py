from koemokit.schema import Prediction


def test_prediction_keeps_shared_fields() -> None:
    prediction = Prediction(text="반가워요", label="기쁨", confidence=0.9)

    assert prediction.text == "반가워요"
    assert prediction.label == "기쁨"
    assert prediction.confidence == 0.9

