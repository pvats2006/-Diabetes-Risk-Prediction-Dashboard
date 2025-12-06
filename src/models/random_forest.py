from sklearn.ensemble import RandomForestClassifier
from src.config.settings import RF_PARAMS

def get_random_forest_model():
    """
    Returns a RandomForestClassifier configured with RF_PARAMS.
    """
    return RandomForestClassifier(**RF_PARAMS)
