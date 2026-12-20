
"""
BMAKIT v1.0.0: Bayesian model averaging with instrumental variables
===================================================================

Dataset: bmakit_iv.xlsx
Excel sheet: IV Data

This example demonstrates BMA-IV estimation using simulated panel data.
"""

from pathlib import Path
import pandas as pd
import bmakit as bk


# ------------------------------------------------------------
# 1. Folders and output directory
# ------------------------------------------------------------

# Supports both script execution and interactive execution in Spyder.

if "__file__" in globals():
    BASE_DIR = Path(__file__).resolve().parent
else:
    BASE_DIR = Path.cwd()

DATA_FILE = BASE_DIR / "bmakit_iv.xlsx"
OUTPUT_DIR = BASE_DIR / "output_iv"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

if not DATA_FILE.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATA_FILE}\n"
        "Place bmakit_iv.xlsx in the same folder as this script."
    )


# ------------------------------------------------------------
# 2. Load and validate IV data
# ------------------------------------------------------------

df = pd.read_excel(DATA_FILE, sheet_name="IV Data")

required_columns = [
    "individual", "period", "gdpg",
    "eda", "polaid", "aid2pol", "eda2", "gdp",
    "assas", "m21", "eth_a", "pol", "pol2",
    "lpop", "arms1", "polarms", "polpop", "polpop2",
    "polgdp", "polgdp2"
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

if df.duplicated(["individual", "period"]).any():
    raise ValueError(
        "Duplicate individual-period observations found."
    )

df = df.sort_values(
    ["individual", "period"]
).reset_index(drop=True)

# Check balanced panel structure.
if (
    df.groupby("individual")["period"].nunique().nunique() != 1
):
    raise ValueError("The example requires a balanced panel.")

N = df["individual"].nunique()
T = df["period"].nunique()

print("\nIV DATA")
print(f"Individuals: {N}")
print(f"Periods: {T}")
print(f"Observations: {len(df)}")


# ------------------------------------------------------------
# 3. Specify BMA-IV model
# ------------------------------------------------------------

iv_spec = bk.IVSpec(
    y="gdpg",
    id="individual",
    time="period",
    endog="eda polaid aid2pol eda2 gdp",
    exog="assas m21 eth_a pol pol2",
    instruments="lpop arms1 polarms polpop polpop2 polgdp polgdp2",
    gmm={"gdp": 0, "eda": 1},
    time_dummies="auto"
)


# ------------------------------------------------------------
# 4. Estimate BMA-IV
# ------------------------------------------------------------

print("\nEstimating BMA-IV ...")

iv_res = bk.fit(df, iv_spec)


# ------------------------------------------------------------
# 5. Save estimation results
# ------------------------------------------------------------

# Save estimation summary.
summary_text = str(iv_res.summary())

(OUTPUT_DIR / "BMA_IV_summary.txt").write_text(
    summary_text,
    encoding="utf-8"
)

print(summary_text)

# Save available result tables.
all_tables = iv_res.tables()

for table_name, table in all_tables.items():

    safe_name = "".join(
        ch if ch.isalnum() or ch in ("_", "-") else "_"
        for ch in str(table_name)
    )

    if isinstance(table, pd.DataFrame):
        table.to_csv(
            OUTPUT_DIR / f"BMA_IV_{safe_name}.csv",
            index=True
        )
    else:
        (OUTPUT_DIR / f"BMA_IV_{safe_name}.txt").write_text(
            str(table),
            encoding="utf-8"
        )

# Save model specification.
iv_spec.to_json(
    str(OUTPUT_DIR / "BMA_IV_specification.json")
)


