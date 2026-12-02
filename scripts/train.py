from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

from document_intelligence_ml.evaluation import save_confusion_matrix
from document_intelligence_ml.dataset_loader import load_news_dataset
from document_intelligence_ml.training import (
    create_model,
    save_model,
    split_training_data,
    train_model,
)


CATEGORY_NAMES = ["World", "Sports", "Business", "Sci/Tech"]


def main():
    dataset = load_news_dataset("train")

    x_train, x_val, y_train, y_val = split_training_data(dataset)

    print(f"Training samples: {len(x_train)}")
    print(f"Validation samples: {len(x_val)}")

    model = create_model()
    model = train_model(model, x_train, y_train)
    save_model(model, "models/news_classifier.pkl")

    predictions = model.predict(x_val)

    accuracy = accuracy_score(y_val, predictions)
    f1 = f1_score(y_val, predictions, average="macro")

    print(f"\nAccuracy: {accuracy:.4f}")
    print(f"Macro F1: {f1:.4f}")

    print("\nClassification Report:")
    print(
        classification_report(
            y_val,
            predictions,
            labels=[0, 1, 2, 3],
            target_names=CATEGORY_NAMES,
        )
    )

    print("Confusion Matrix:")
    print(confusion_matrix(y_val, predictions, labels=[0, 1, 2, 3]))

    save_confusion_matrix(
        y_val,
        predictions,
        "reports/confusion_matrix.png",
    )

if __name__ == "__main__":
    main()
