from pathlib import Path

import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix


CATEGORY_NAMES = ["World", "Sports", "Business", "Sci/Tech"]


def save_confusion_matrix(y_true, y_pred, output_path: str):
    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1, 2, 3],
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=CATEGORY_NAMES,
    )

    display.plot(cmap="Blues", values_format="d")

    plt.title("AG News Classification — Validation Confusion Matrix")
    plt.tight_layout()

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close()
