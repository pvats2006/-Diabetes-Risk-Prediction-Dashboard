from pathlib import Path

# Root paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

RAW_TRAIN_PATH = RAW_DATA_DIR / "train.csv"
RAW_TEST_PATH = RAW_DATA_DIR / "test.csv"
RAW_SAMPLE_SUB_PATH = RAW_DATA_DIR / "sample_submission.csv"

PROCESSED_TRAIN_FEATURES = PROCESSED_DATA_DIR / "train_features.csv"
PROCESSED_TRAIN_TARGET = PROCESSED_DATA_DIR / "train_target.csv"
PROCESSED_TEST_FEATURES = PROCESSED_DATA_DIR / "test_features.csv"

EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"
LOGS_DIR = EXPERIMENTS_DIR / "logs"
PLOTS_DIR = LOGS_DIR / "plots"
OOF_PRED_DIR = EXPERIMENTS_DIR / "oof_predictions"
TEST_PRED_DIR = EXPERIMENTS_DIR / "test_predictions"

MODELS_DIR = PROJECT_ROOT / "models"
INFERENCE_DIR = PROJECT_ROOT / "inference"

TARGET_COL = "diagnosed_diabetes"
ID_COL = "id"

# Column definitions
NUMERIC_FEATURES = [
    "age",
    "alcohol_consumption_per_week",
    "physical_activity_minutes_per_week",
    "diet_score",
    "sleep_hours_per_day",
    "screen_time_hours_per_day",
    "bmi",
    "waist_to_hip_ratio",
    "systolic_bp",
    "diastolic_bp",
    "heart_rate",
    "cholesterol_total",
    "hdl_cholesterol",
    "ldl_cholesterol",
    "triglycerides",
]

CATEGORICAL_FEATURES = [
    "gender",
    "ethnicity",
    "education_level",
    "income_level",
    "smoking_status",
    "employment_status",
]

BINARY_FEATURES = [
    "family_history_diabetes",
    "hypertension_history",
    "cardiovascular_history",
]

# CV settings
N_SPLITS = 5
RANDOM_STATE = 42

# Blending weights
BLEND_WEIGHTS = {
    "logistic_regression": 0.2,
    "random_forest": 0.3,
    "lightgbm": 0.5,
}

# Model hyperparameters
LOG_REG_PARAMS = {
    "C": 0.7,
    "max_iter": 2000,
    "class_weight": "balanced",
    "solver": "lbfgs",
}

RF_PARAMS = {
    "n_estimators": 400,
    "max_depth": 8,
    "min_samples_split": 20,
    "min_samples_leaf": 10,
    "n_jobs": -1,
    "class_weight": "balanced",
    "random_state": RANDOM_STATE,
}

LGBM_PARAMS = {
    "n_estimators": 1000,
    "learning_rate": 0.03,
    "num_leaves": 31,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_alpha": 0.1,
    "reg_lambda": 0.1,
    "objective": "binary",
    "random_state": RANDOM_STATE,
}