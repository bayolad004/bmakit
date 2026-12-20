# BMAKIT
### Bayesian Model Averaging for Panel Data and Instrumental-Variable Models

[![Python](https://img.shields.io/badge/Python-3.x-blue.svg)](https://www.python.org/)
[![Version](https://img.shields.io/badge/version-1.0.0-brightgreen.svg)](https://github.com/bayolad004/bmakit)
[![GitHub](https://img.shields.io/badge/GitHub-bayolad004%2Fbmakit-black?logo=github)](https://github.com/bayolad004/bmakit)

**BMAKIT** is a Python package for Bayesian model averaging in panel-data econometrics and instrumental-variable models.

The package brings together three panel-data estimation methods:

- **BACE-SDM**
- **BMA-FLS**
- **BAMLE**

It also provides **BMA-IV**, a Bayesian model-averaging framework for models involving potentially endogenous explanatory variables and candidate instrumental variables.

BMAKIT is designed to support applied econometric research, model uncertainty analysis and empirical applications using panel data.

---

## Table of Contents

1. [Overview](#1-overview)
2. [Features](#2-features)
3. [Installation](#3-installation)
4. [Package Structure](#4-package-structure)
5. [Data Format](#5-data-format)
6. [Panel-Data Estimation](#6-panel-data-estimation)
7. [Understanding Panel Results](#7-understanding-panel-results)
8. [Instrumental-Variable Estimation](#8-instrumental-variable-estimation-bma-iv)
9. [Understanding BMA-IV Results](#9-understanding-bma-iv-results)
10. [Running the Examples](#10-running-the-examples)
11. [Lower-Level Interfaces](#11-lower-level-interfaces)
12. [Implementation Details](#12-implementation-details)
13. [References](#13-references)
14. [Testing](#14-testing)
15. [Getting Started](#15-getting-started)

## 1. Overview

BMAKIT provides a common Python interface for Bayesian model averaging in panel-data applications.

| Module | Methods | Application |
|---|---|---|
| `bmakit.panel` | BACE-SDM, BMA-FLS, BAMLE | Panel-data models |
| `bmakit.iv` | BMA-IV | Models with potentially endogenous regressors and instrumental variables |

The package supports model estimation, posterior summaries, model comparisons and examination of variable inclusion probabilities.

Users can work through the high-level interfaces using variable names or use the lower-level interfaces for direct numerical input and estimation configuration.

## 2. Features

| Feature | Description |
|---|---|
| BACE-SDM | Bayesian model averaging for panel-data specifications |
| BMA-FLS | Bayesian model averaging using a fixed-effects least-squares approach |
| BAMLE | Bayesian model averaging using maximum-likelihood estimation |
| BMA-IV | Bayesian model averaging for instrumental-variable models |
| Model uncertainty | Evaluation of alternative explanatory-variable combinations |
| Endogeneity classification | Modelling uncertainty about the exogeneity status of specified regressors |
| Instrument selection | Examination of candidate instruments within the model search |
| Posterior summaries | Posterior inclusion probabilities and model-averaged coefficients |
| Reproducibility | Random seeds and serialised model specifications |
| Simulation | Simulated panel datasets for demonstration |

## 3. Installation

### Requirements

BMAKIT uses Python and the following core dependencies:

- NumPy
- SciPy

The example scripts additionally use pandas, matplotlib and an Excel-reading engine.

### Install from GitHub

Clone the repository:

```bash
git clone https://github.com/bayolad004/bmakit.git
```

Enter the project directory:

```bash
cd bmakit
```

Install the package:

```bash
python -m pip install -e .
```

For the full dependencies required by the examples:

```bash
python -m pip install -e ".[full]"
```

### Install directly from GitHub

```bash
python -m pip install https://github.com/bayolad004/bmakit/archive/refs/heads/main.zip
```

### Import the package

```python
import bmakit as bk
```

## 4. Package Structure

```text
bmakit/
│
├── README.md
├── pyproject.toml
│
├── bmakit/
│   ├── __init__.py
│   ├── api.py
│   ├── simulate.py
│   │
│   ├── panel/
│   │   ├── __init__.py
│   │   ├── config.py
│   │   ├── data.py
│   │   ├── bace.py
│   │   ├── fls.py
│   │   ├── bamle.py
│   │   ├── results.py
│   │   └── presets.py
│   │
│   └── iv/
│       ├── __init__.py
│       ├── config.py
│       ├── data.py
│       ├── gmm.py
│       ├── likelihood.py
│       ├── linalg.py
│       ├── model.py
│       ├── sampler.py
│       ├── diagnostics.py
│       ├── policy.py
│       └── runner.py
│
└── examples/
    ├── bmakit_panel_example.py
    ├── panel_data.xlsx
    ├── bmakit_iv_example.py
    └── bmakit_iv.xlsx
```

## 5. Data Format

### 5.1 Panel-data structure

The recommended interface uses variable names rather than numerical column positions.

Panel datasets should be arranged in long format, with one observation per unit and time period.

Example:

| country | year | growth | invest | school | trade |
|:---|---:|---:|---:|---:|---:|
| A | 2001 | 2.1 | 18.4 | 6.2 | 35.0 |
| A | 2002 | 2.4 | 19.0 | 6.4 | 36.1 |
| B | 2001 | 1.8 | 15.2 | 5.9 | 28.0 |
| B | 2002 | 2.0 | 15.8 | 6.0 | 29.5 |

*These values are illustrative.*

### 5.2 Data requirements

- Each row represents one unit in one period.
- Each unit-period combination must be unique.
- The panel must be balanced by default.
- Estimation variables must have usable values; rows with missing values are dropped and counted.
- For BAMLE, each time-invariant `z` variable must be constant within a unit.

The data layer sorts observations by unit and time, checks duplicate unit-period records, constructs lags when requested and reports dropped observations.

An unbalanced panel produces an error by default. The option `balanced="drop"` can be used to retain units sharing the most common set of periods.

## 6. Panel-Data Estimation

BMAKIT provides a high-level interface through `PanelSpec` and `bk.fit()`.

### 6.1 Basic estimation

```python
import pandas as pd
import bmakit as bk

# Load panel dataset
df = pd.read_csv("mydata.csv")

# Define model specification
spec = bk.PanelSpec(
    y="growth",
    id="country",
    time="year",
    x="invest school trade",
    lag="auto",
    method="bace",
    prior_mean_model_size=5,
    random_theta=True,
    nloop=100_000,
    burnin=20_000,
    seed=1
)

# Estimate model
res = bk.fit(df, spec)

# Display results
print(res.summary())
```

Replace the variable names and estimation settings with those appropriate for your dataset and research design.

### 6.2 Selecting an estimator

| Method | Estimator |
|---|---|
| `"bace"` | BACE-SDM |
| `"fls"` | BMA-FLS |
| `"bamle"` | BAMLE |

For BAMLE, time-invariant variables can be specified through `z`.

### 6.3 Main `PanelSpec` settings

| Setting | Meaning |
|---|---|
| `y` | Dependent-variable column |
| `id` | Unit identifier, such as country, firm or individual |
| `time` | Time-period column |
| `x` | Candidate time-varying regressors |
| `z` | Time-invariant variables used by BAMLE |
| `lag` | `"auto"` creates a lag of `y`; an existing column name uses that column; `None` means no lag |
| `method` | `"bace"`, `"fls"` or `"bamle"` |
| `prior_mean_model_size` | Prior expected number of included regressors |
| `random_theta` | Selects the random-θ prior when `True` |
| `nloop` | Number of sampler iterations |
| `burnin` | Initial iterations discarded before posterior summaries |
| `seed` | Random seed |

### 6.4 Save and reload specifications

```python
spec.to_json("spec.json")

spec2 = bk.PanelSpec.from_json("spec.json")
```

### 6.5 Inspect results

```python
# Estimation summary
print(res.summary())

# Results as a DataFrame
table = res.to_dataframe()

# Five leading models
print(res.top(5))

# Posterior inclusion probability plot
res.plot_pip()
```

## 7. Understanding Panel Results

Bayesian model averaging evaluates alternative combinations of explanatory variables.

The main output measures include:

| Measure | Meaning |
|---|---|
| Posterior Inclusion Probability (PIP) | Posterior probability that a variable is included in the model |
| Posterior Mean | Model-averaged coefficient estimate |
| Posterior Standard Deviation | Posterior uncertainty around the coefficient |
| t-statistic | Posterior mean divided by posterior standard deviation |
| Posterior Mean Model Size | Average number of regressors included in sampled models |
| Acceptance Rate | Share of proposed sampler moves accepted |

A PIP close to 1 indicates strong posterior support for including a variable under the specified model and priors. A PIP close to 0 indicates relatively little support for inclusion.

A PIP should not be interpreted as the probability that a variable has a causal effect.

Coefficient signs and magnitudes should be interpreted in relation to variable definitions, units, transformations and the underlying research design.

## 8. Instrumental-Variable Estimation: BMA-IV

### 8.1 Overview

BMA-IV is designed for models involving potentially endogenous explanatory variables and candidate instruments.

It considers alternative choices of:

- Explanatory variables.
- Instrumental variables.
- Exogeneity classifications.

### 8.2 Basic BMA-IV example

```python
import pandas as pd
import bmakit as bk

# Load instrumental-variable dataset
bd = pd.read_csv("your_iv_data.csv")

# Estimate BMA-IV
iv = bk.fit(
    bd,
    bk.IVSpec(
        y="gdpg",
        id="individual",
        time="period",
        endog="eda polaid aid2pol eda2 gdp",
        exog="assas m21 eth_a pol pol2",
        instruments="lpop arms1 polarms polpop polpop2 polgdp polgdp2",
        gmm={"gdp": 0, "eda": 1},
        time_dummies="auto"
    )
)

# Display results
print(iv.summary())
print(iv.tables()["endogenous"])
```

The variable names above are those used in the example application. Replace them with the corresponding columns in your dataset.

### 8.3 BMA-IV inputs

| Input | Meaning |
|---|---|
| `y` | Dependent variable |
| `id` | Unit identifier |
| `time` | Time-period identifier |
| `endog` | Candidate regressors that may be endogenous |
| `exog` | Regressors treated as exogenous |
| `instruments` | Candidate instrumental variables |
| `gmm` | GMM-style instrument settings for specified variables and lag choices |
| `time_dummies` | Period indicators; `"auto"` requests automatic time indicators |

## 9. Understanding BMA-IV Results

BMA-IV results are organised into three groups.

### 9.1 Exogenous variables

Reports posterior inclusion probabilities, posterior means and posterior quantiles for variables treated as exogenous. Period indicators may also appear here.

### 9.2 Endogenous variables

Two probabilities are reported:

| Measure | Meaning |
|---|---|
| `pr_nonzero` | Probability that the coefficient is nonzero |
| `pr_endogenous` | Probability that the variable is classified as endogenous |

These probabilities describe different aspects of the model. The posterior mean and quantiles describe the coefficient distribution.

### 9.3 Instruments

The `prob_used` measure reports how frequently an instrument is selected during the model search.

Instrument relevance and the exclusion restriction should be justified separately as part of the research design.

## 10. Running the Examples

BMAKIT includes two demonstration workflows using simulated Excel datasets.

### 10.1 Included examples

| Example script | Dataset | Purpose |
|---|---|---|
| `bmakit_panel_example.py` | `panel_data.xlsx` | Estimates BACE-SDM, BMA-FLS and BAMLE using `PanelSpec` |
| `bmakit_iv_example.py` | `bmakit_iv.xlsx` | Estimates BMA-IV using `IVSpec` |

The Excel files contain simulated demonstration data.

### 10.2 Install example dependencies

From the project directory:

```bash
python -m pip install -e ".[full]"
```

### 10.3 Example directory

```text
examples/
│
├── bmakit_panel_example.py
├── panel_data.xlsx
├── bmakit_iv_example.py
└── bmakit_iv.xlsx
```

### 10.4 Run the panel example

```bash
python examples/bmakit_panel_example.py
```

The script estimates BACE-SDM, BMA-FLS and BAMLE.

Results are written to:

```text
examples/output_panel/
```

The script saves estimation summaries, model-result tables, leading models, specification files and posterior inclusion probability plots.

### 10.5 Run the BMA-IV example

```bash
python examples/bmakit_iv_example.py
```

Results are written to:

```text
examples/output_iv/
```

The script saves the estimation summary, result tables and model specification.

### 10.6 Running in Spyder

When running the scripts interactively in Spyder:

1. Open the example script.
2. Set the working directory to the `examples/` folder.
3. Confirm that the corresponding Excel workbook is in that folder.
4. Run the entire script.

## 11. Lower-Level Interfaces

BMAKIT also provides lower-level interfaces for users who work directly with numerical arrays.

### 11.1 Panel array interface

```python
from bmakit import BMAConfig, run_bace_sdm, simulate_growth_panel

# Generate simulated panel data
sim = simulate_growth_panel(
    n=80,
    t=8,
    kx=8,
    kz=3,
    seed=1
)

# Configure estimation
cfg = BMAConfig(
    data=sim.data,
    t=sim.t,
    y_col=0,
    lag_col=1,
    regressor_cols=sim.x_cols,
    z_cols=sim.z_cols,
    nloop=10_000,
    burnin=3_000,
    prior_mean_model_size=3,
    seed=42
)

# Estimate model
res = run_bace_sdm(cfg)
```

### 11.2 Array layout requirements

- The panel must be balanced.
- Arrange rows in unit-major order: all periods for unit 1, followed by all periods for unit 2, and so on.
- Values must be numeric, with no missing values in variables used by the estimator.
- `data=` accepts an array or DataFrame.
- `data_path=` accepts a CSV or whitespace-delimited file.
- Use `skiprows=` when the input file contains a header.

Time effects are removed by cross-sectional demeaning. Unit effects are removed by orthogonal deviations for BACE and BAMLE, or by the within transformation for FLS.

### 11.3 Lower-level BMA-IV interface

The lower-level BMA-IV API uses `BMAIVConfig` and `run_bma_iv`.

```python
from bmakit import BMAIVConfig, run_bma_iv

cfg = BMAIVConfig(
    data_path="path/to/your_iv_data.txt",
    n_obs_raw=359,
    n_iter=250_000,
    burn=5_000,
    potencia=1.0,
    seed=1
)

res = run_bma_iv(cfg, diagnostics=True)
```

Useful result entries include:

```python
res["pip_v4_cold"]
res["pip_exogi_cold"]
res["gamma_cold"]
```

The `summarize_policy(res)` function provides the documented aid-effectiveness policy summaries.

### 11.4 Main BMA-IV options

| Option | Meaning |
|---|---|
| `g_prior` | `"fixed"` or `"beta"` |
| `model_prior` | `"flat"` or `"beta_binomial"` |
| `thin_coefficients` | Saves coefficient draws every k iterations |
| `instrument_mode` | `"one_lag"` or `"provided"` |

The `gmm_style_data(base, individual, period, gdp, eda)` function constructs the 35 GMM-style instruments described in `Create_GMM_Inst.do`.

## 12. Implementation Details

A few implementation details affect how users specify and run models:

- BACE-SDM and BMA-FLS support specifications without a lagged dependent variable (`lag_col=None`).
- Scaling is optional.
- The `presets.SH_SCALE_FACTORS` preset is intended for the corresponding SH application data.
- Users can provide an initial model with `init_model=[...]`; otherwise, the sampler uses its default initialisation.
- The panel estimators include numerical-stability and computational features.

For lower-level options, consult the relevant configuration and function documentation in the source code.

## 13. References

The package's panel and instrumental-variable implementations are informed by published Bayesian model-averaging applications.

**Moral-Benito, E. (2012).** Determinants of economic growth: A Bayesian panel data approach. *The Review of Economics and Statistics*, 94(2), 566–579.

https://doi.org/10.1162/REST_a_00154

**León-González, R., & Montolio, D. (2015).** Endogeneity and panel data in growth regressions: A Bayesian model averaging approach. *Journal of Macroeconomics*, 46, 23–39.

https://doi.org/10.1016/j.jmacro.2015.07.003

## 14. Testing

Run the test suite from the project directory:

```bash
python -m unittest discover -s tests -v
```

The tests cover selected numerical routines, model calculations and simulated estimation cases.

## 15. Getting Started

The recommended starting point is to install BMAKIT with its full dependencies and run one of the supplied demonstration scripts.

```bash
python -m pip install -e ".[full]"

python examples/bmakit_panel_example.py

python examples/bmakit_iv_example.py
```

The examples use simulated datasets and demonstrate the panel-data and instrumental-variable workflows.

After running the examples, adapt the model specifications and input data to your research application.

---

## Data and Privacy

The example workflows use simulated demonstration data. Application datasets used during development or replication are not required to use the package or be included in a public GitHub repository.

Researchers using their own data should ensure that confidential information is not included in publicly shared files.

---

**Repository:** https://github.com/bayolad004/bmakit

**Package:** `bmakit`

**Version:** 1.0.0
