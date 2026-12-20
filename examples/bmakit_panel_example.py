
"""
BMAKIT v1.0.0: Panel-data example
=================================

Dataset: panel_data.xlsx
Excel sheet: Panel Data

This example demonstrates:
1. BACE-SDM
2. BMA-FLS
3. BAMLE

The dataset contains simulated panel data for demonstration purposes.
"""

from pathlib import Path
import io
import contextlib

import pandas as pd
import matplotlib.pyplot as plt
import bmakit as bk


# ------------------------------------------------------------
# 1. Folders and output directory
# ------------------------------------------------------------

# Locate the folder containing this script.
if "__file__" in globals():
    BASE_DIR = Path(__file__).resolve().parent
else:
    BASE_DIR = Path.cwd()

DATA_FILE = BASE_DIR / "panel_data.xlsx"
OUTPUT_DIR = BASE_DIR / "output_panel"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

if not DATA_FILE.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATA_FILE}\n"
        "Place panel_data.xlsx in the same folder as this script."
    )


# ------------------------------------------------------------
# 2. Load and validate panel data
# ------------------------------------------------------------

df = pd.read_excel(DATA_FILE, sheet_name="Panel Data")

required_columns = [
    "country",
    "year",
    "growth",
    "investment",
    "education",
    "trade",
    "inflation",
    "population_growth",
    "institutional_quality"
]

if df.empty:
    raise ValueError("The dataset is empty.")

missing_columns = set(required_columns) - set(df.columns)

if missing_columns:
    raise ValueError(
        f"Missing required columns: {sorted(missing_columns)}"
    )

df = df[required_columns].copy()

if df.isna().any().any():
    raise ValueError("Missing values found in the dataset.")

if df.duplicated(["country", "year"]).any():
    raise ValueError("Duplicate country-year observations found.")

df = df.sort_values(
    ["country", "year"]
).reset_index(drop=True)

# Check balanced panel structure.
if df.groupby("country")["year"].nunique().nunique() != 1:
    raise ValueError("The example requires a balanced panel.")

# Check that the BAMLE Z variable is time-invariant.
if not (
    df.groupby("country")["institutional_quality"].nunique() == 1
).all():
    raise ValueError(
        "institutional_quality must be constant within each country."
    )

N = df["country"].nunique()
T = df["year"].nunique()

print("\nPANEL DATA")
print(f"Countries: {N}")
print(f"Periods: {T}")
print(f"Observations: {len(df)}")


# ------------------------------------------------------------
# 3. Common model settings
# ------------------------------------------------------------

X_VARIABLES = [
    "investment",
    "education",
    "trade",
    "inflation",
    "population_growth"
]

COMMON_SETTINGS = {
    "y": "growth",
    "id": "country",
    "time": "year",
    "x": X_VARIABLES,
    "lag": "auto",
    "prior_mean_model_size": 3,
    "random_theta": True,
    "nloop": 10000,
    "burnin": 3000,
    "seed": 123
}


# ------------------------------------------------------------
# 4. Helper function to save estimation results
# ------------------------------------------------------------

def save_panel_results(model_name, result, specification):
    """Save model summaries, tables, top models and PIP plots."""

    # Save summary.
    summary_buffer = io.StringIO()

    with contextlib.redirect_stdout(summary_buffer):
        print(result.summary())

    (OUTPUT_DIR / f"{model_name}_summary.txt").write_text(
        summary_buffer.getvalue(),
        encoding="utf-8"
    )

    # Save model results.
    model_table = result.to_dataframe()

    if isinstance(model_table, pd.DataFrame):
        model_table.to_csv(
            OUTPUT_DIR / f"{model_name}_model_results.csv",
            index=True
        )
    else:
        (OUTPUT_DIR / f"{model_name}_model_results.txt").write_text(
            str(model_table),
            encoding="utf-8"
        )

    # Save top five models.
    top_buffer = io.StringIO()

    with contextlib.redirect_stdout(top_buffer):
        print(result.top(5))

    (OUTPUT_DIR / f"{model_name}_top5_models.txt").write_text(
        top_buffer.getvalue(),
        encoding="utf-8"
    )

    # Save model specification.
    specification.to_json(
        str(OUTPUT_DIR / f"{model_name}_specification.json")
    )

    # Save posterior inclusion probability plot.
    plt.close("all")
    result.plot_pip()

    plt.savefig(
        OUTPUT_DIR / f"{model_name}_pip_plot.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close("all")


# ------------------------------------------------------------
# 5. BACE-SDM estimation
# ------------------------------------------------------------

print("\nEstimating BACE-SDM ...")

spec_bace = bk.PanelSpec(
    **COMMON_SETTINGS,
    method="bace"
)

res_bace = bk.fit(df, spec_bace)

save_panel_results("BACE_SDM", res_bace, spec_bace)


# ------------------------------------------------------------
# 6. BMA-FLS estimation
# ------------------------------------------------------------

print("\nEstimating BMA-FLS ...")

spec_fls = bk.PanelSpec(
    **COMMON_SETTINGS,
    method="fls"
)

res_fls = bk.fit(df, spec_fls)

save_panel_results("BMA_FLS", res_fls, spec_fls)


# ------------------------------------------------------------
# 7. BAMLE estimation
# ------------------------------------------------------------

print("\nEstimating BAMLE ...")

spec_bamle = bk.PanelSpec(
    **COMMON_SETTINGS,
    method="bamle",
    z=["institutional_quality"]
)

res_bamle = bk.fit(df, spec_bamle)

save_panel_results("BAMLE", res_bamle, spec_bamle)

