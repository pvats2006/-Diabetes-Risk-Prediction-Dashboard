import pandas as pd
from pathlib import Path

from src.config.settings import (
    RAW_SAMPLE_SUB_PATH,
    TEST_PRED_DIR,
    ID_COL,
)

def make_submission(pred_file_name: str = "blend_stacking_test.csv",
                    output_name: str = "submission.csv"):
    """
    Build a submission file by merging sample_submission.csv
    with the chosen test prediction file on 'id'.
    """
    # Paths
    pred_path = Path(TEST_PRED_DIR) / pred_file_name

    # Load sample submission and predictions
    sample_sub = pd.read_csv(RAW_SAMPLE_SUB_PATH)
    preds = pd.read_csv(pred_path)

    # Rename prediction column to 'diagnosed_diabetes'
    if "test_pred" in preds.columns:
        preds = preds.rename(columns={"test_pred": "diagnosed_diabetes"})

    # Merge on id
    submission = sample_sub.drop(columns=["diagnosed_diabetes"], errors="ignore") \
        .merge(preds[[ID_COL, "diagnosed_diabetes"]], on=ID_COL, how="left")

    # Safety: if any missing predictions, fill with 0.5
    submission["diagnosed_diabetes"] = submission["diagnosed_diabetes"].fillna(0.5)

    # Save to project root as submission.csv
    out_path = Path(output_name)
    submission.to_csv(out_path, index=False)
    print(f"Saved submission file to: {out_path.resolve()}")

if __name__ == "__main__":
    # default: use stacking blend
    make_submission(pred_file_name="blend_stacking_test.csv",
                    output_name="submission.csv")
