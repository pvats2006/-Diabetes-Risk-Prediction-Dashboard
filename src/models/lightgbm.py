from lightgbm import LGBMClassifier
from src.config.settings import LGBM_PARAMS

def get_lightgbm_model():
    """
    Returns an LGBMClassifier configured with LGBM_PARAMS.
    """
    return LGBMClassifier(**LGBM_PARAMS)
