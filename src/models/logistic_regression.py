from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from src.config.settings import LOG_REG_PARAMS, ID_COL

def get_logistic_regression_model(feature_names):
    """
    Returns a pipeline: StandardScaler + LogisticRegression.
    Scales all feature columns except the ID.
    """
    clf = LogisticRegression(**LOG_REG_PARAMS)

    # We will configure columns at training time:
    pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("log_reg", clf),
        ]
    )
    return pipeline
