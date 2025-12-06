import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import LogisticRegression

from src.config.settings import (
    PROCESSED_TRAIN_TARGET,
    OOF_PRED_DIR,
    TEST_PRED_DIR,
    BLEND_WEIGHTS,
    MODELS_DIR,
    TARGET_COL,
    ID_COL,
)
from src.utils.metrics import compute_classification_metrics, plot_and_save_metrics
from src.utils.logger import get_logger
from src.utils.helpers import ensure_dir

logger = get_logger("blend")

BASE_MODELS = ["logistic_regression", "random_forest", "lightgbm"]

def load_oof_and_test_preds():
    oof_list = []
    test_list = []

    for model_name in BASE_MODELS:
        oof_df = pd.read_csv(Path(OOF_PRED_DIR) / f"{model_name}_oof.csv")
        oof_df.rename(columns={"oof_pred": f"{model_name}_oof"}, inplace=True)
        oof_list.append(oof_df)

        test_df = pd.read_csv(Path(TEST_PRED_DIR) / f"{model_name}_test.csv")
        test_df.rename(columns={"test_pred": f"{model_name}_test"}, inplace=True)
        test_list.append(test_df)

    oof_merged = oof_list[0]
    for df in oof_list[1:]:
        oof_merged = oof_merged.merge(df, on=ID_COL)

    test_merged = test_list[0]
    for df in test_list[1:]:
        test_merged = test_merged.merge(df, on=ID_COL)

    return oof_merged, test_merged

def weighted_blend(oof_merged: pd.DataFrame, test_merged: pd.DataFrame):
    logger.info("Performing weighted average blend...")
    y = pd.read_csv(PROCESSED_TRAIN_TARGET)[TARGET_COL]

    oof_preds = np.zeros(len(oof_merged))
    test_preds = np.zeros(len(test_merged))

    for model_name, weight in BLEND_WEIGHTS.items():
        oof_preds += weight * oof_merged[f"{model_name}_oof"].values
        test_preds += weight * test_merged[f"{model_name}_test"].values

    metrics = compute_classification_metrics(y_true=y, y_pred_proba=oof_preds)
    logger.info(f"Weighted blend metrics: {metrics}")

    ensure_dir(OOF_PRED_DIR)
    ensure_dir(TEST_PRED_DIR)

    blend_oof_df = pd.DataFrame({ID_COL: oof_merged[ID_COL], "oof_pred": oof_preds})
    blend_oof_path = Path(OOF_PRED_DIR) / "blend_weighted_oof.csv"
    blend_oof_df.to_csv(blend_oof_path, index=False)

    blend_test_df = pd.DataFrame({ID_COL: test_merged[ID_COL], "test_pred": test_preds})
    blend_test_path = Path(TEST_PRED_DIR) / "blend_weighted_test.csv"
    blend_test_df.to_csv(blend_test_path, index=False)

    plot_and_save_metrics(y_true=y, y_pred_proba=oof_preds, model_name="blend_weighted")

    return metrics

def stacking_blend(oof_merged: pd.DataFrame, test_merged: pd.DataFrame):
    logger.info("Performing stacking (meta-model) blend...")
    y = pd.read_csv(PROCESSED_TRAIN_TARGET)[TARGET_COL]

    X_meta = oof_merged[[f"{m}_oof" for m in BASE_MODELS]].values
    X_meta_test = test_merged[[f"{m}_test" for m in BASE_MODELS]].values

    meta_model = LogisticRegression()
    meta_model.fit(X_meta, y)

    oof_preds = meta_model.predict_proba(X_meta)[:, 1]
    test_preds = meta_model.predict_proba(X_meta_test)[:, 1]

    metrics = compute_classification_metrics(y_true=y, y_pred_proba=oof_preds)
    logger.info(f"Stacking blend metrics: {metrics}")

    ensure_dir(OOF_PRED_DIR)
    ensure_dir(TEST_PRED_DIR)
    ensure_dir(MODELS_DIR)

    stack_oof_df = pd.DataFrame({ID_COL: oof_merged[ID_COL], "oof_pred": oof_preds})
    stack_oof_path = Path(OOF_PRED_DIR) / "blend_stacking_oof.csv"
    stack_oof_df.to_csv(stack_oof_path, index=False)

    stack_test_df = pd.DataFrame({ID_COL: test_merged[ID_COL], "test_pred": test_preds})
    stack_test_path = Path(TEST_PRED_DIR) / "blend_stacking_test.csv"
    stack_test_df.to_csv(stack_test_path, index=False)

    plot_and_save_metrics(y_true=y, y_pred_proba=oof_preds, model_name="blend_stacking")

    meta_model_path = Path(MODELS_DIR) / "stacker_logreg.joblib"
    joblib.dump(meta_model, meta_model_path)
    logger.info(f"Stacker meta-model saved to {meta_model_path}")

    return metrics

def main():
    oof_merged, test_merged = load_oof_and_test_preds()
    logger.info("=== Weighted Blending ===")
    weighted_blend(oof_merged, test_merged)
    logger.info("=== Stacking Blending ===")
    stacking_blend(oof_merged, test_merged)

if __name__ == "__main__":
    main()
