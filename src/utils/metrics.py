import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from sklearn.metrics import (
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    log_loss,
    confusion_matrix,
    brier_score_loss,
    RocCurveDisplay,
    PrecisionRecallDisplay,
    accuracy_score,
)
from sklearn.calibration import calibration_curve

from src.config.settings import PLOTS_DIR
from .helpers import ensure_dir

def compute_classification_metrics(y_true, y_pred_proba, threshold: float = 0.5):
    """
    Compute standard binary classification metrics given probabilities.
    """
    y_pred = (y_pred_proba >= threshold).astype(int)

    metrics = {
        "roc_auc": roc_auc_score(y_true, y_pred_proba),
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred),
        "recall": recall_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
        "log_loss": log_loss(y_true, y_pred_proba),
        "brier_score": brier_score_loss(y_true, y_pred_proba),
        "confusion_matrix": confusion_matrix(y_true, y_pred),
    }
    return metrics

def plot_and_save_metrics(y_true, y_pred_proba, model_name: str):
    """
    Generate ROC, PR, calibration, and confusion matrix plots
    for a given model and save to disk.
    """
    ensure_dir(PLOTS_DIR)

    # ROC curve
    RocCurveDisplay.from_predictions(y_true, y_pred_proba)
    plt.title(f"ROC Curve - {model_name}")
    plt.savefig(Path(PLOTS_DIR) / f"{model_name}_roc_curve.png")
    plt.close()

    # Precision-Recall curve
    PrecisionRecallDisplay.from_predictions(y_true, y_pred_proba)
    plt.title(f"Precision-Recall Curve - {model_name}")
    plt.savefig(Path(PLOTS_DIR) / f"{model_name}_pr_curve.png")
    plt.close()

    # Calibration curve
    prob_true, prob_pred = calibration_curve(y_true, y_pred_proba, n_bins=10)
    plt.plot(prob_pred, prob_true, marker="o")
    plt.plot([0, 1], [0, 1], "--")
    plt.xlabel("Mean Predicted Probability")
    plt.ylabel("Fraction of Positives")
    plt.title(f"Calibration Curve - {model_name}")
    plt.savefig(Path(PLOTS_DIR) / f"{model_name}_calibration_curve.png")
    plt.close()

    # Confusion matrix
    cm = confusion_matrix(y_true, (y_pred_proba >= 0.5).astype(int))
    fig, ax = plt.subplots()
    im = ax.imshow(cm, interpolation="nearest")
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=[0, 1],
        yticks=[0, 1],
        xticklabels=["0", "1"],
        yticklabels=["0", "1"],
        ylabel="True label",
        xlabel="Predicted label",
        title=f"Confusion Matrix - {model_name}",
    )
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="white")
    plt.tight_layout()
    plt.savefig(Path(PLOTS_DIR) / f"{model_name}_confusion_matrix.png")
    plt.close()
