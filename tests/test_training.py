from document_intelligence_ml.training import (
    create_model,
    load_model,
    save_model,
    split_training_data,
    train_model,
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

def test_model_training():
    texts = [
        "football team wins championship",
        "soccer team scores winning goal",
        "basketball player wins tournament",
        "stock market rises today",
        "company reports strong earnings",
        "investors expect market growth",
    ]
    labels = [1, 1, 1, 2, 2, 2]

    model = create_model()
    trained_model = train_model(model, texts, labels)

    predictions = trained_model.predict([
        "football team wins tournament",
        "stock market reports growth",
    ])

    assert len(predictions) == 2
    assert set(predictions).issubset({1, 2})


def test_model_save_and_load(tmp_path):
    texts = [
        "football team wins championship",
        "soccer team scores winning goal",
        "basketball player wins tournament",
        "stock market rises today",
        "company reports strong earnings",
        "investors expect market growth",
    ]
    labels = [1, 1, 1, 2, 2, 2]

    model = train_model(create_model(), texts, labels)

    model_path = tmp_path / "classifier.joblib"
    save_model(model, str(model_path))

    loaded_model = load_model(str(model_path))

    assert model_path.exists()
    assert list(loaded_model.predict(texts)) == list(model.predict(texts))
