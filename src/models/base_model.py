import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.model_selection import StratifiedKFold
from sklearn.base import clone

from src.config.settings import (
    N_SPLITS,
    RANDOM_STATE,
    OOF_PRED_DIR,
    TEST_PRED_DIR,
    ID_COL,
)
from src.utils.helpers import ensure_dir
from src.utils.logger import get_logger

logger = get_logger("oof_utils")

def generate_oof_predictions(
    model,
    model_name: str,
    X: pd.DataFrame,
    y: pd.Series,
    X_test: pd.DataFrame = None,
):
    """
    Perform StratifiedKFold CV for a given model, returning:
    - OOF predictions for train
    - Averaged predictions for test
    Also saves them to disk.
    """
    ensure_dir(OOF_PRED_DIR)
    ensure_dir(TEST_PRED_DIR)

    skf = StratifiedKFold(
        n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE
    )

    oof_preds = np.zeros(len(X))
    test_preds = np.zeros(len(X_test)) if X_test is not None else None

    X_values = X.drop(columns=[ID_COL]).values
    X_test_values = X_test.drop(columns=[ID_COL]).values if X_test is not None else None

    fold_models = []

    for fold, (train_idx, val_idx) in enumerate(skf.split(X_values, y), 1):
        logger.info(f"[{model_name}] Starting fold {fold}/{N_SPLITS}...")
        X_train, X_val = X_values[train_idx], X_values[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

        clf = clone(model)

        # LightGBM-specific early stopping (optional)
        if model_name == "lightgbm":
            clf.fit(
                X_train,
                y_train,
                eval_set=[(X_val, y_val)],
                eval_metric="auc",
                verbose=False,
            )
        else:
            clf.fit(X_train, y_train)

        fold_models.append(clf)
        val_pred = clf.predict_proba(X_val)[:, 1]
        oof_preds[val_idx] = val_pred

        if X_test_values is not None:
            test_pred = clf.predict_proba(X_test_values)[:, 1]
            test_preds += test_pred / N_SPLITS

        logger.info(f"[{model_name}] Finished fold {fold}.")

    # Save OOF
    oof_df = pd.DataFrame(
        {
            ID_COL: X[ID_COL].values,
            "oof_pred": oof_preds,
        }
    )
    oof_path = Path(OOF_PRED_DIR) / f"{model_name}_oof.csv"
    oof_df.to_csv(oof_path, index=False)
    logger.info(f"[{model_name}] OOF predictions saved to {oof_path}")

    # Save test
    if X_test is not None and test_preds is not None:
        test_df = pd.DataFrame(
            {
                ID_COL: X_test[ID_COL].values,
                "test_pred": test_preds,
            }
        )
        test_path = Path(TEST_PRED_DIR) / f"{model_name}_test.csv"
        test_df.to_csv(test_path, index=False)
        logger.info(f"[{model_name}] Test predictions saved to {test_path}")

    return oof_preds, test_preds, fold_models
