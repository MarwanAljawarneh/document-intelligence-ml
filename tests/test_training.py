
from document_intelligence_ml.training import (
    create_model,
    split_training_data,
)


def test_training_split():
    dataset = {
        "text": [f"Article {i}" for i in range(40)],
        "label": [i % 4 for i in range(40)],
    }

    x_train, x_val, y_train, y_val = split_training_data(dataset)

    assert len(x_train) == 32
    assert len(x_val) == 8
    assert len(y_train) == 32
    assert len(y_val) == 8

    assert set(x_train).isdisjoint(x_val)


def test_model_pipeline():
    model = create_model()

    assert list(model.named_steps) == ["tfidf", "classifier"]
