from pathlib import Path

import pandas as pd


FILE_PATH = Path(__file__).resolve().parent / "result" / "precision_recall_action.xlsx"


def compute_metrics_by_model(file_path: str | Path = FILE_PATH) -> pd.DataFrame:
    """Compute micro-averaged precision, recall, and F1 for each model."""
    columns = ["TP", "FP", "FN"]
    data = pd.read_excel(file_path, usecols=["model_name", *columns])
    grouped = data.groupby("model_name", as_index=False, sort=False)[columns].sum()

    true_positives = grouped["TP"]
    predicted = true_positives + grouped["FP"]
    expected = true_positives + grouped["FN"]
    f1_denominator = predicted + expected
    grouped["precision"] = true_positives.div(predicted.where(predicted > 0)).fillna(0.0)
    grouped["recall"] = true_positives.div(expected.where(expected > 0)).fillna(0.0)
    grouped["f1"] = (2 * true_positives).div(f1_denominator.where(f1_denominator > 0)).fillna(0.0)

    return grouped.round({"precision": 3, "recall": 3, "f1": 3})

if __name__ == "__main__":
    results = compute_metrics_by_model(FILE_PATH)
    if results.empty:
        print(f"No results found in {FILE_PATH.name}.")
    else:
        print(results.to_string(index=False, na_rep="N/A", float_format="{:.3f}".format))
