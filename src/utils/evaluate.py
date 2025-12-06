import pandas as pd
from pathlib import Path

from src.config.settings import PROCESSED_TRAIN_TARGET, OOF_PRED_DIR, TARGET_COL
from src.utils.logger import get_logger
from src.utils.metrics import compute_classification_metrics, plot_and_save_metrics

logger = get_logger("evaluate")

def evaluate_model(model_name: str):
    logger.info(f"Evaluating model: {model_name}")
    y = pd.read_csv(PROCESSED_TRAIN_TARGET)[TARGET_COL]

    oof_path = Path(OOF_PRED_DIR) / f"{model_name}_oof.csv"
    oof_df = pd.read_csv(oof_path)
    y_pred_proba = oof_df["oof_pred"].values

    metrics = compute_classification_metrics(y_true=y, y_pred_proba=y_pred_proba)
    logger.info(f"{model_name} metrics: {metrics}")

    plot_and_save_metrics(y_true=y, y_pred_proba=y_pred_proba, model_name=model_name)

    return metrics

def main():
    for model_name in ["logistic_regression", "random_forest", "lightgbm", "blend_weighted", "blend_stacking"]:
        try:
            evaluate_model(model_name)
        except FileNotFoundError:
            logger.warning(f"No OOF file found for {model_name}, skipping.")

if __name__ == "__main__":
    main()
