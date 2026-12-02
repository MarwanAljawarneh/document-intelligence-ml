from pathlib import Path

import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from document_intelligence_ml.vectorization import create_vectorizer


RANDOM_STATE = 42
VALIDATION_SIZE = 0.2


def split_training_data(dataset):
    texts = dataset["text"]
    labels = dataset["label"]

    return train_test_split(
        texts,
        labels,
        test_size=VALIDATION_SIZE,
        random_state=RANDOM_STATE,
        stratify=labels,
    )


def create_model() -> Pipeline:
    return Pipeline(
        steps=[
            ("tfidf", create_vectorizer()),
            ("classifier", LogisticRegression(max_iter=1000)),
        ]
    )


def train_model(model: Pipeline, x_train, y_train) -> Pipeline:
    model.fit(x_train, y_train)
    return model


def save_model(model: Pipeline, output_path: str) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, path)


def load_model(model_path: str) -> Pipeline:
    return joblib.load(model_path)
