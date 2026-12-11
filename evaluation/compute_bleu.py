from pathlib import Path

import pandas as pd


FILE_PATH = Path(__file__).resolve().parent / "result" / "bleu_action.xlsx"


def compute_avg_bleu_by_model(file_path: str | Path = FILE_PATH) -> pd.DataFrame:
    """Compute mean action-parameter BLEU for each model."""
    columns = ["sum_bleu", "count_params"]
    data = pd.read_excel(file_path, usecols=["model_name", *columns])
    grouped = data.groupby("model_name", as_index=False, sort=False)[columns].sum()

    counts = grouped["count_params"]
    grouped["avg_bleu"] = grouped["sum_bleu"].div(counts.where(counts > 0))

    return grouped.round({"avg_bleu": 3})

if __name__ == "__main__":
    results = compute_avg_bleu_by_model(FILE_PATH)
    if results.empty:
        print(f"No results found in {FILE_PATH.name}.")
    else:
        print(results.to_string(index=False, na_rep="N/A", float_format="{:.3f}".format))
