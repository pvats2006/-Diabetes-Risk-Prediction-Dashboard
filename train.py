import joblib
import pandas as pd
from pathlib import Path

from src.config.settings import (
    PROCESSED_TRAIN_FEATURES,
    PROCESSED_TRAIN_TARGET,
    PROCESSED_TEST_FEATURES,
    MODELS_DIR,
    TARGET_COL,
    ID_COL,
)
from src.utils.helpers import ensure_dir
from src.utils.logger import get_logger
from src.utils.metrics import compute_classification_metrics
from .logistic_regression import get_logistic_regression_model
from .random_forest import get_random_forest_model
from .lightgbm_model import get_lightgbm_model
from .oof_utils import generate_oof_predictions

logger = get_logger("train")

MODEL_GETTERS = {
    "logistic_regression": get_logistic_regression_model,
    "random_forest": get_random_forest_model,
    "lightgbm": get_lightgbm_model,
}

def load_processed_data():
    X = pd.read_csv(PROCESSED_TRAIN_FEATURES)
    y = pd.read_csv(PROCESSED_TRAIN_TARGET)[TARGET_COL]
    X_test = pd.read_csv(PROCESSED_TEST_FEATURES)
    return X, y, X_test

def train_single_model(model_name: str):
    assert model_name in MODEL_GETTERS, f"Unknown model_name: {model_name}"
    logger.info(f"Loading processed data for {model_name}...")
    X, y, X_test = load_processed_data()

    if model_name == "logistic_regression":
        base_model = MODEL_GETTERS[model_name](feature_names=X.drop(columns=[ID_COL]).columns)
    else:
        base_model = MODEL_GETTERS[model_name]()

    logger.info(f"Generating OOF predictions for {model_name}...")
    oof_preds, test_preds, fold_models = generate_oof_predictions(
        base_model,
        model_name=model_name,
        X=X,
        y=y,
        X_test=X_test,
    )

    logger.info(f"Computing CV metrics for {model_name}...")
    metrics = compute_classification_metrics(y_true=y, y_pred_proba=oof_preds)
    logger.info(f"{model_name} metrics: {metrics}")

    # Train final model on full data (for inference)
    logger.info(f"Training final {model_name} on full data...")
    X_full = X.drop(columns=[ID_COL]).values

    if model_name == "logistic_regression":
        final_model = MODEL_GETTERS[model_name](feature_names=X.drop(columns=[ID_COL]).columns)
    else:
        final_model = MODEL_GETTERS[model_name]()

    final_model.fit(X_full, y)

    ensure_dir(MODELS_DIR)
    model_path = Path(MODELS_DIR) / f"{model_name}_full.joblib"
    joblib.dump(final_model, model_path)
    logger.info(f"Saved final {model_name} model to {model_path}")

    return metrics

def main():
    for model_name in ["logistic_regression", "random_forest", "lightgbm"]:
        logger.info(f"==== Training {model_name} ====")
        train_single_model(model_name)
        logger.info(f"==== Finished {model_name} ====")

if __name__ == "__main__":
    main()
