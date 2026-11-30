from sklearn.metrics import accuracy_score, f1_score

from document_intelligence_ml.dataset_loader import load_news_dataset
from document_intelligence_ml.training import (
    create_model,
    split_training_data,
    train_model,
)


def main():
    dataset = load_news_dataset("train")

    x_train, x_val, y_train, y_val = split_training_data(dataset)

    print(f"Training samples: {len(x_train)}")
    print(f"Validation samples: {len(x_val)}")

    model = create_model()
    model = train_model(model, x_train, y_train)

    predictions = model.predict(x_val)

    accuracy = accuracy_score(y_val, predictions)
    f1 = f1_score(y_val, predictions, average="macro")

    print(f"Accuracy: {accuracy:.4f}")
    print(f"Macro F1: {f1:.4f}")


if __name__ == "__main__":
    main()