from pathlib import Path

import pandas as pd


FILE_PATH = Path(__file__).resolve().parent / "result" / "Ldn.xlsx"


def compute_avg_Ldn_by_model(file_path: str | Path = FILE_PATH) -> pd.DataFrame:
    """Compute normalized action-sequence Levenshtein distance for each model."""
    columns = ["Ld", "gt_n"]
    data = pd.read_excel(file_path, usecols=["model_name", *columns])
    grouped = data.groupby("model_name", as_index=False, sort=False)[columns].sum()

    counts = grouped["gt_n"]
    grouped["Ldn"] = grouped["Ld"].div(counts.where(counts > 0))

    return grouped.round({"Ldn": 3})

if __name__ == "__main__":
    results = compute_avg_Ldn_by_model(FILE_PATH)
    if results.empty:
        print(f"No results found in {FILE_PATH.name}.")
    else:
        print(results.to_string(index=False, na_rep="N/A", float_format="{:.3f}".format))
