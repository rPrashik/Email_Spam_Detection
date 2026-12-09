import numpy as np
import pandas as pd

from backend.predictor import Predictor
from backend.schemas import Prediction


def test_model_output_and_consistency(predictor):
    texts = ["Meeting notes", "WIN MONEY NOW!!!"]
    scores, rows, _ = predictor.infer(texts)
    frame = pd.DataFrame(rows)
    assert list(frame.columns) == list(predictor.pipeline.feature_names_in_)
    assert frame.uppercase_ratio.dtype.kind == "f"
    assert all(frame[name].dtype.kind == "i" for name in frame.columns[1:] if name != "uppercase_ratio")
    classes = predictor.pipeline.predict(frame)
    np.testing.assert_allclose(Predictor().infer(texts)[0], scores)
    for index, row in enumerate(predictor.predict(texts, "manual")):
        outcome = Prediction.model_validate(row)
        assert outcome.predicted_class == predictor.metadata["class_mapping"][str(classes[index])]
        assert outcome.decision_score == scores[index]
        assert outcome.processing_ms > 0
        assert outcome.timestamp.tzinfo is not None
