import joblib
import pandas as pd
import numpy as np
from pathlib import Path

from src.config.settings import MODELS_DIR, ID_COL, RAW_TRAIN_PATH, TARGET_COL
from src.utils.logger import get_logger
from src.data.preprocess import Preprocessor

logger = get_logger("predictor")

class DiabetesPredictor:
    """
    High-level inference API:
    - Rebuilds & fits Preprocessor from raw train.csv
    - Loads base models and optional stacker
    - Accepts raw patient data (like test.csv schema)
    - Returns calibrated risk probabilities
    """

    def __init__(self):
        self.preprocessor = None
        self.base_models = {}
        self.meta_model = None
        self._load_artifacts()

    def _load_artifacts(self):
        logger.info("Loading models and rebuilding preprocessor from train.csv...")
        
        # Fit Preprocessor on raw train.csv (same as training)
        train_df = pd.read_csv(RAW_TRAIN_PATH)
        if ID_COL not in train_df.columns:
            train_df.insert(0, ID_COL, range(1, len(train_df) + 1))
        X_train = train_df.drop(columns=[TARGET_COL])
        
        self.preprocessor = Preprocessor()
        self.preprocessor.fit(X_train)

        # Load trained full models
        for model_name in ["logistic_regression", "random_forest", "lightgbm"]:
            model_path = Path(MODELS_DIR) / f"{model_name}_full.joblib"
            if not model_path.exists():
                raise FileNotFoundError(
                    f"Trained model not found: {model_path}. "
                    f"Run `python -m src.models.train` first."
                )
            self.base_models[model_name] = joblib.load(model_path)

        # Load optional stacker (meta-model)
        meta_model_path = Path(MODELS_DIR) / "stacker_logreg.joblib"
        if meta_model_path.exists():
            self.meta_model = joblib.load(meta_model_path)
            logger.info("Loaded stacker meta-model.")
        else:
            logger.info("No stacker meta-model found; using weighted blend fallback.")

    def predict_proba(self, raw_df: pd.DataFrame) -> np.ndarray:
        """
        raw_df: DataFrame with same columns as test.csv (including id, excluding diagnosed_diabetes)
        Returns: numpy array of risk probabilities.
        """
        df = raw_df.copy()
        if ID_COL not in df.columns:
            df.insert(0, ID_COL, range(1, len(df) + 1))

        # Preprocess
        X_proc = self.preprocessor.transform(df)
        X_values = X_proc.drop(columns=[ID_COL]).values

        base_preds = {}
        for model_name, model in self.base_models.items():
            base_preds[model_name] = model.predict_proba(X_values)[:, 1]

        preds_matrix = np.column_stack(
            [base_preds["logistic_regression"], base_preds["random_forest"], base_preds["lightgbm"]]
        )

        if self.meta_model is not None:
            risk_proba = self.meta_model.predict_proba(preds_matrix)[:, 1]
        else:
            # Weighted blend fallback
            from src.config.settings import BLEND_WEIGHTS
            risk_proba = (
                BLEND_WEIGHTS["logistic_regression"] * base_preds["logistic_regression"]
                + BLEND_WEIGHTS["random_forest"] * base_preds["random_forest"]
                + BLEND_WEIGHTS["lightgbm"] * base_preds["lightgbm"]
            )

        return risk_proba

    def predict_json(self, raw_df: pd.DataFrame):
        """
        Returns a list of dicts with {id, risk_probability}.
        """
        probs = self.predict_proba(raw_df)
        results = []
        for idx, p in enumerate(probs):
            pid = raw_df.iloc[idx].get(ID_COL, idx + 1)
            results.append({"id": int(pid), "risk_probability": float(p)})
        return results

if __name__ == "__main__":
    from src.config.settings import RAW_TEST_PATH

    if Path(RAW_TEST_PATH).exists():
        test_df = pd.read_csv(RAW_TEST_PATH)
        predictor = DiabetesPredictor()
        preds = predictor.predict_json(test_df.head(5))
        for row in preds:
            print(row)
    else:
        logger.info("RAW test.csv not found under data/raw/.")
