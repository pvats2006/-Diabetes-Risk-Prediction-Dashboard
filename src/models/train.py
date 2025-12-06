import joblib
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import StratifiedKFold

from src.config.settings import (
    PROCESSED_TRAIN_FEATURES,
    PROCESSED_TRAIN_TARGET,
    PROCESSED_TEST_FEATURES,
    MODELS_DIR,
    OOF_PRED_DIR,
    TEST_PRED_DIR,
    TARGET_COL,
    ID_COL,
    N_SPLITS,
    RANDOM_STATE,
)
from src.utils.helpers import ensure_dir
from src.utils.logger import get_logger
from src.utils.metrics import compute_classification_metrics, plot_and_save_metrics
from .logistic_regression import get_logistic_regression_model
from .random_forest import get_random_forest_model
from .lightgbm import get_lightgbm_model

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

def generate_oof_predictions(base_model, model_name: str, X: pd.DataFrame, y: pd.Series, X_test: pd.DataFrame):
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    
    oof_preds = np.zeros(len(X))
    test_preds = np.zeros(len(X_test))
    fold_models = []
    
    X_features = X.drop(columns=[ID_COL])
    X_test_features = X_test.drop(columns=[ID_COL])
    
    for fold, (train_idx, val_idx) in enumerate(skf.split(X_features, y)):
        logger.info(f"Training fold {fold + 1}/{N_SPLITS}")
        
        X_train_fold = X_features.iloc[train_idx]
        X_val_fold = X_features.iloc[val_idx]
        y_train_fold = y.iloc[train_idx]
        
        if hasattr(base_model, 'steps'):
            # Pipeline case
            model = base_model.__class__(base_model.steps)
        else:
            model = base_model.__class__(**base_model.get_params())
        model.fit(X_train_fold, y_train_fold)
        
        val_pred = model.predict_proba(X_val_fold)[:, 1]
        oof_preds[val_idx] = val_pred
        
        test_pred = model.predict_proba(X_test_features)[:, 1]
        test_preds += test_pred / N_SPLITS
        
        fold_models.append(model)
    
    # Save OOF and test predictions
    ensure_dir(OOF_PRED_DIR)
    ensure_dir(TEST_PRED_DIR)
    
    oof_df = pd.DataFrame({ID_COL: X[ID_COL], "oof_pred": oof_preds})
    oof_path = Path(OOF_PRED_DIR) / f"{model_name}_oof.csv"
    oof_df.to_csv(oof_path, index=False)
    
    test_df = pd.DataFrame({ID_COL: X_test[ID_COL], "test_pred": test_preds})
    test_path = Path(TEST_PRED_DIR) / f"{model_name}_test.csv"
    test_df.to_csv(test_path, index=False)
    
    return oof_preds, test_preds, fold_models

def train_single_model(model_name: str):
    logger.info(f"Loading processed data for {model_name}...")
    X, y, X_test = load_processed_data()

    if model_name == "logistic_regression":
        feature_names = X.drop(columns=[ID_COL]).columns
        base_model = MODEL_GETTERS[model_name](feature_names)
    else:
        base_model = MODEL_GETTERS[model_name]()

    logger.info(f"Generating OOF predictions for {model_name}...")
    oof_preds, test_preds, fold_models = generate_oof_predictions(
        base_model, model_name, X, y, X_test
    )

    logger.info(f"Computing CV metrics for {model_name}...")
    metrics = compute_classification_metrics(y_true=y, y_pred_proba=oof_preds)
    logger.info(f"{model_name} metrics: {metrics}")

    # Plot and save metrics
    plot_and_save_metrics(y_true=y, y_pred_proba=oof_preds, model_name=model_name)

    # Train final model on full data
    logger.info(f"Training final {model_name} on full data...")
    X_full = X.drop(columns=[ID_COL])
    if model_name == "logistic_regression":
        feature_names = X.drop(columns=[ID_COL]).columns
        final_model = MODEL_GETTERS[model_name](feature_names)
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