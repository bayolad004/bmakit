# BMAKIT
### Bayesian Model Averaging for Panel Data and Instrumental-Variable Models

[![Python](https://img.shields.io/badge/Python-3.x-blue.svg)](https://www.python.org/)
[![GitHub repository](https://img.shields.io/badge/GitHub-bayolad004%2Fbmakit-black?logo=github)](https://github.com/bayolad004/bmakit)
[![Version](https://img.shields.io/badge/version-1.0.0-brightgreen.svg)](https://github.com/bayolad004/bmakit)
[![Status](https://img.shields.io/badge/status-research%20software-blue.svg)](https://github.com/bayolad004/bmakit)

**BMAKIT** is a Python package for Bayesian model averaging (BMA) in panel-data econometrics. It provides a unified framework for estimating panel-data models and models involving potentially endogenous explanatory variables and instrumental variables.

The package combines three panel-data estimation approaches:

- **BACE-SDM** – Bayesian Averaging of Classical Estimates for Spatial/Dynamic panel-type specifications.
- **BMA-FLS** – Bayesian Model Averaging using the Fixed-Effects Least Squares approach.
- **BAMLE** – Bayesian Averaging using Maximum Likelihood Estimation.

It also implements **BMA-IV**, a Bayesian model-averaging framework for instrumental-variable models that allows uncertainty over explanatory variables, instruments and exogeneity classifications.

BMAKIT is intended for applied econometric research, replication exercises and methodological experimentation.

---

## Table of Contents

1. [Features](#1-features)
2. [Installation](#2-installation)
3. [Package Structure](#3-package-structure)
4. [Data Format](#4-data-format)
5. [Panel-Data Estimation](#5-panel-data-estimation)
6. [Understanding Panel Results](#6-understanding-panel-results)
7. [Instrumental-Variable Estimation](#7-instrumental-variable-estimation-bma-iv)
8. [Understanding BMA-IV Results](#8-understanding-bma-iv-results)
9. [Running the Examples](#9-running-the-examples)
10. [Lower-Level Interfaces](#10-lower-level-interfaces)
11. [Implementation Details](#11-implementation-details)
12. [References and Methodological Background](#12-references-and-methodological-background)
13. [Known Limitations](#13-known-limitations)
14. [Verification and Testing](#14-verification-and-testing)
15. [Before Reporting Results](#15-before-reporting-results)

---

## 1. Features

BMAKIT provides the following capabilities:

| Feature | Description |
|---|---|
| BACE-SDM | Bayesian model averaging for dynamic panel specifications. |
| BMA-FLS | Bayesian model averaging using a fixed-effects least-squares approach. |
| BAMLE | Bayesian model averaging using maximum-likelihood estimation. |
| BMA-IV | Bayesian model averaging for instrumental-variable models. |
| Model uncertainty | Evaluates alternative combinations of explanatory variables. |
| Endogeneity classification | Allows uncertainty over whether specified regressors are endogenous. |
| Instrument selection | Evaluates candidate instruments within the model search. |
| Posterior summaries | Reports posterior inclusion probabilities and model-averaged coefficients. |
| Reproducibility | Supports random seeds and serialised model specifications. |
| Simulation | Provides simulated panel data for demonstration and testing. |

The package offers both a high-level interface based on variable names and lower-level interfaces for users who need direct control over numerical data and estimation settings.

## 2. Installation

### Requirements

BMAKIT uses Python and its core numerical dependencies.

The core installation requires:

- NumPy
- SciPy

The demonstration scripts additionally use:

- pandas
- matplotlib
- An Excel-reading engine for `.xlsx` files

### Install from the GitHub repository

Clone the repository:

```bash
git clone https://github.com/bayolad004/bmakit.git
```

Move into the project directory:

```bash
cd bmakit
```

Install the package:

```bash
python -m pip install -e .
```

To install the additional dependencies required by the examples:

```bash
python -m pip install -e ".[full]"
```

### Install directly from GitHub

You can also install the development version without manually cloning the repository:

```bash
python -m pip install https://github.com/bayolad004/bmakit/archive/refs/heads/main.zip
```

### Upgrade

To update an existing installation from the repository:

```bash
git pull origin main
python -m pip install -e ".[full]" --upgrade
```

Import the package:

```python
import bmakit as bk
```

## 3. Package Structure

BMAKIT is organised into two main estimation modules.

| Module | Estimators | Main application |
|---|---|---|
| `bmakit.panel` | BACE-SDM, BMA-FLS, BAMLE | Dynamic and growth-type panel models |
| `bmakit.iv` | BMA-IV | Models with potentially endogenous regressors and instrumental variables |

The main project structure is:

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

## 4. Data Format

### 4.1 Panel-data structure

The recommended interface uses variable names rather than numerical column positions.

Panel datasets should be arranged in long format, with one observation per unit and time period.

For example:

| country | year | growth | invest | school | trade |
|:---|---:|---:|---:|---:|---:|
| A | 2001 | 2.1 | 18.4 | 6.2 | 35.0 |
| A | 2002 | 2.4 | 19.0 | 6.4 | 36.1 |
| B | 2001 | 1.8 | 15.2 | 5.9 | 28.0 |
| B | 2002 | 2.0 | 15.8 | 6.0 | 29.5 |

*Note: These values are illustrative and do not represent actual empirical observations.*

### 4.2 Data requirements

- Each row represents one unit in one period.
- Each unit-period combination must be unique.
- The panel must be balanced by default.
- Estimation variables must contain usable values. Rows with missing values are dropped and counted.
- For BAMLE, each time-invariant `z` variable must be constant within a unit.

The data-processing layer sorts observations by unit and time, checks duplicate unit-period records, constructs lags when requested and reports dropped observations.

By default, an unbalanced panel produces an error. The option `balanced="drop"` can be used to retain units sharing the most common set of periods.

## 5. Panel-Data Estimation

BMAKIT provides a common high-level interface through `PanelSpec` and `bk.fit()`.

### 5.1 Basic estimation example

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

Replace the variable names and estimation settings with those appropriate for your research design.

### 5.2 Selecting an estimator

The `method` argument determines the panel estimator.

| Method | Estimator |
|---|---|
| `"bace"` | BACE-SDM |
| `"fls"` | BMA-FLS |
| `"bamle"` | BAMLE |

For BAMLE, time-invariant variables can be specified through `z`.

### 5.3 Main `PanelSpec` settings

| Setting | Meaning |
|---|---|
| `y` | Dependent-variable column |
| `id` | Unit identifier, such as country, firm or individual |
| `time` | Time-period identifier |
| `x` | Candidate time-varying regressors; list or space-separated string |
| `z` | Time-invariant variables used by BAMLE |
| `lag` | `"auto"` creates a lag of `y`; an existing column name uses that column; `None` means no lag |
| `method` | `"bace"`, `"fls"` or `"bamle"` |
| `prior_mean_model_size` | Prior expected number of included regressors |
| `random_theta` | Selects the random-θ prior when `True`; fixed and random-θ priors are supported |
| `nloop` | Number of sampler iterations |
| `burnin` | Initial iterations discarded before posterior summaries |
| `seed` | Random seed |

### 5.4 Save and reload a specification

Model specifications can be saved and reloaded:

```python
spec.to_json("spec.json")

spec2 = bk.PanelSpec.from_json("spec.json")
```

### 5.5 Inspect estimation results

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

The results interface provides estimation summaries, model-level information, leading models and posterior inclusion probability plots.

## 6. Understanding Panel Results

Bayesian model averaging evaluates alternative combinations of explanatory variables rather than relying on one predetermined specification.

The main reported measures are:

| Measure | Interpretation |
|---|---|
| Posterior Inclusion Probability (PIP) | Posterior probability that a variable is included in the model |
| Posterior Mean | Model-averaged coefficient estimate |
| Posterior Standard Deviation | Posterior uncertainty around the coefficient |
| t-statistic | Posterior mean divided by posterior standard deviation |
| Posterior Mean Model Size | Average number of regressors included in sampled models |
| Acceptance Rate | Share of proposed sampler moves accepted |

### Interpreting PIPs

A PIP close to 1 indicates strong posterior support for including a variable under the specified model and priors.

A PIP close to 0 indicates relatively little posterior support for inclusion.

Importantly, a PIP is **not the probability that a variable has a causal effect**.

### Interpreting coefficients

The coefficient sign indicates the direction of the estimated association, given the model and variable coding.

The substantive magnitude depends on the variables' units and transformations. A coefficient should not be described as an elasticity unless the model uses transformations that justify that interpretation.

A large absolute t-statistic means the posterior mean is large relative to its posterior standard deviation. It should be interpreted together with the PIP, model specification and research design.

## 7. Instrumental-Variable Estimation: BMA-IV

### 7.1 Overview

BMA-IV is designed for models in which some explanatory variables may be endogenous.

Endogeneity may arise when explanatory variables are jointly determined with the dependent variable or correlated with the model error.

BMA-IV considers alternative choices of:

- Explanatory variables.
- Instrumental variables.
- Exogeneity classifications.

It provides a Bayesian framework for accounting for uncertainty over these model components.

### 7.2 Basic BMA-IV example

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

# Display endogenous-variable results
print(iv.tables()["endogenous"])
```

The variable names above are those used in the example application. Replace them with the corresponding columns in your own dataset.

### 7.3 BMA-IV inputs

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

## 8. Understanding BMA-IV Results

The BMA-IV output is divided into three main groups.

### 8.1 Exogenous variables

Reports posterior inclusion probabilities, posterior means and posterior quantiles for variables treated as exogenous.

Period indicators may also appear in this group.

### 8.2 Endogenous variables

The endogenous-variable output reports two distinct probabilities:

| Measure | Meaning |
|---|---|
| `pr_nonzero` | Probability that the coefficient is nonzero |
| `pr_endogenous` | Probability that the variable is classified as endogenous |

These probabilities answer different questions.

A variable may have a high probability of a nonzero coefficient but a low probability of being endogenous.

The posterior mean and quantiles describe the coefficient distribution. If an interval includes zero, the coefficient sign is uncertain at that interval level.

### 8.3 Instruments

The `prob_used` measure reports how frequently an instrument is selected during the model search.

Frequent selection does not establish instrument validity.

Researchers must separately justify:

**Relevance:** The instrument helps explain the endogenous regressor.

**Exclusion:** The instrument affects the dependent variable only through the endogenous regressor, conditional on the model.

Instrument-selection probability is not a test of either assumption.

## 9. Running the Examples

BMAKIT includes two demonstration workflows using simulated Excel datasets.

The example datasets are provided to demonstrate the package and are separate from original or confidential research data.

### 9.1 Included examples

| Example script | Dataset | Purpose |
|---|---|---|
| `bmakit_panel_example.py` | `panel_data.xlsx` | Estimates BACE-SDM, BMA-FLS and BAMLE using `PanelSpec` |
| `bmakit_iv_example.py` | `bmakit_iv.xlsx` | Estimates BMA-IV using `IVSpec` |

### 9.2 Install example dependencies

From the project directory, run:

```bash
python -m pip install -e ".[full]"
```

### 9.3 Example directory

The scripts and their corresponding Excel workbooks should be in the same `examples/` folder:

```text
examples/
│
├── bmakit_panel_example.py
├── panel_data.xlsx
│
├── bmakit_iv_example.py
└── bmakit_iv.xlsx
```

### 9.4 Run the panel example

From the project root:

```bash
python examples/bmakit_panel_example.py
```

This example estimates:

1. BACE-SDM
2. BMA-FLS
3. BAMLE

The script saves estimation summaries, model-result tables, leading models, specification files and posterior inclusion probability plots.

Results are written to:

```text
examples/output_panel/
```

### 9.5 Run the BMA-IV example

From the project root:

```bash
python examples/bmakit_iv_example.py
```

The script estimates the BMA-IV specification and saves the estimation summary, result tables and model specification.

Results are written to:

```text
examples/output_iv/
```

### 9.6 Running in Spyder

If running the scripts interactively in Spyder:

1. Open the relevant example script.
2. Set the working directory to the `examples/` folder.
3. Confirm that the corresponding Excel workbook is in that folder.
4. Run the entire script.

Each script locates its workbook relative to the script location when executed as a standalone Python file.

## 10. Lower-Level Interfaces

BMAKIT also provides lower-level interfaces for users who work directly with numerical arrays or need access to additional estimation controls.

Most users should start with the high-level interfaces described above.

### 10.1 Panel array interface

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

### 10.2 Array layout requirements

- The panel must be balanced.
- Arrange rows in unit-major order: all periods for unit 1, followed by all periods for unit 2, and so on.
- Values must be numeric, with no missing values in variables used by the estimator.
- `data=` accepts an array or DataFrame.
- `data_path=` accepts a CSV or whitespace-delimited file.
- Use `skiprows=` when the input file contains a header.

Time effects are removed by cross-sectional demeaning. Unit effects are removed by orthogonal deviations for BACE and BAMLE, or by the within transformation for FLS.

### 10.3 Lower-level BMA-IV interface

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
res["pip_v4_cold"]       # P(gamma != 0) for endogenous regressors
res["pip_exogi_cold"]    # Probability a variable is treated as endogenous
res["gamma_cold"]        # Coefficient draws
```

The `summarize_policy(res)` function provides the documented aid-effectiveness policy summaries.

### 10.4 Main BMA-IV lower-level options

| Option | Meaning |
|---|---|
| `g_prior` | `"fixed"` or `"beta"` |
| `model_prior` | `"flat"` or `"beta_binomial"` |
| `thin_coefficients` | Saves coefficient draws every k iterations to reduce computation |
| `instrument_mode` | `"one_lag"` or `"provided"` |

The fixed `g` prior uses \(g=N^{potencia}\), as in `returns3_5_Rodney_new`.

The beta option uses the beta hyper-prior described in the project notes. The beta-binomial model prior follows the documented Ley-Steel form and the GAUSS expression noted in the source.

With random `g`, convergence diagnostics fix `g` and `g_e` at their posterior medians, as described in the GAUSS README.

The `gmm_style_data(base, individual, period, gdp, eda)` function constructs the 35 GMM-style instruments described in `Create_GMM_Inst.do`.

## 11. Implementation Details

A few implementation details affect how users specify and run models:

- BACE-SDM and BMA-FLS support specifications without a lagged dependent variable (`lag_col=None`).
- Scaling is optional.
- The `presets.SH_SCALE_FACTORS` preset is intended only for the corresponding SH application data and should not be applied to unrelated datasets.
- Users can provide an initial model with `init_model=[...]`; otherwise, the sampler uses its default initialisation.
- The panel estimators include numerical-stability and computational improvements, and validate common data and specification problems before estimation.

For lower-level options, consult the relevant configuration and function documentation in the source code.

## 12. References and Methodological Background

BMAKIT's panel and instrumental-variable implementations are informed by published Bayesian model-averaging applications.

### 12.1 Panel-data model averaging

**Moral-Benito (2012)** applies Bayesian model averaging to panel growth regressions with country-specific fixed effects, addressing model uncertainty and endogeneity concerns.

The package's panel methods provide related estimation approaches: BACE-SDM, BMA-FLS and BAMLE.

Estimation involves evaluating alternative regressor combinations under specified model and coefficient priors, then summarising posterior inclusion probabilities and model-averaged coefficients.

### 12.2 Bayesian model averaging with endogeneity

**León-González and Montolio (2015)** develop Bayesian model averaging for fixed-effects panel regressions while allowing uncertainty over explanatory variables, instruments and exogeneity restrictions.

BMAKIT's BMA-IV implementation follows this general framework using model search and MCMC sampling.

Its outputs summarise posterior support for coefficients, instrument inclusion and endogenous-variable classifications.

The project may include scripts for reproducing selected comparisons with these papers. Numerical comparisons should be interpreted in light of the data, priors, instrument construction, sampler settings and simulation variation used. Replication results do not guarantee identical estimates in a different environment or on a different dataset.

### References

1. Moral-Benito, E. (2012). Determinants of economic growth: A Bayesian panel data approach. *The Review of Economics and Statistics*, 94(2), 566–579. https://doi.org/10.1162/REST_a_00154

2. León-González, R., & Montolio, D. (2015). Endogeneity and panel data in growth regressions: A Bayesian model averaging approach. *Journal of Macroeconomics*, 46, 23–39. https://doi.org/10.1016/j.jmacro.2015.07.003

## 13. Known Limitations

### 13.1 Hot-chain diagnostics

The functions `bmakit.convergence_hot` and `bmakit.total_visited_probability_hot` port the GAUSS `Converg_Hot` and `Total_Prob_Hot` routines using Chib's method.

The current results have been inconsistent in some tests.

On the BD data, the reported correlation is near zero, while the paper reports a value above 0.86.

Therefore:

- Do not use these hot-chain diagnostic functions as proof of convergence.
- Run multiple chains with different seeds.
- Compare posterior summaries and model visit frequencies across chains.
- The cold-chain diagnostics from `diagnostics=True` are documented as reliable.

### 13.2 Other unimplemented features

The following features are not currently implemented:

- The gamma-prior alternative described for `returns_Steel`; the beta hyper-prior is the available baseline.
- The hot1/hot2 three-temperature variant, which is commented out in the GAUSS code.
- Policy summaries beyond `gA`, `gAP`, `gP` and `gInitial`.

### 13.3 Implementation details flagged for review

The port follows the GAUSS code as written, including two details flagged for review against the original source:

1. The expression `SB4=(DAIM-1-SM4)/SM1` uses `SM1` where `SM4` may have been intended.
2. An assignment in `BayesHotCold` overwrites the gamma-block part of `dif2`.

As in the GAUSS code, `(g, g_e)` are resampled only in the cold state, and exogeneity indicators change only in the cold state.

### 13.4 Cold and hot-cold chains

- `chain="cold"` runs the analytic cold chain. It is faster and deterministic given the model; coefficient draws use the conditional-t approximation.
- `chain="hotcold"` runs the full sampler described in the paper. It uses Gibbs sampling for `(gamma, Sigma, Pi_X, pi00)` in the hot state, model moves scored by the marginal likelihood conditional on `Sigma`, and Metropolis switches between states.

When the hot-cold chain is run, results are stored under keys ending in `_hot` and `_cold`.

`marginal_impacts(res)` uses the hot chain when it is available.

## 14. Verification and Testing

The test suite checks, among other things:

- The orthogonal-deviation routine against its mathematical definition.
- Invariance of the log marginal likelihood to variable ordering.
- Whether the true model is preferred to deliberately incorrect models in clean simulated IV systems.
- Whether endogeneity classification behaves as expected in simulated cases.
- Whether the endogeneity Bayes factor tracks a classical control-function statistic.
- Whether the posterior mean of gamma at the favoured model matches 2SLS in the tested setup.
- Agreement between model visit frequencies and analytic model probabilities in the documented application-data test.

Run the test suite from the project directory:

```bash
python -m unittest discover -s tests -v
```

Passing tests support the implementation in the tested situations. They do not establish that every applied model is correctly specified, that instruments are valid, or that every chain has converged.

The documented comparisons are against published paper results. Exact agreement with the original GAUSS output has not been established.

For a closer implementation check, compare `evaluate_model(cfg, {...})` with the corresponding GAUSS `evaluate(...)` result using the same authorised input data and specification.

## 15. Before Reporting Results

Before presenting estimates in a thesis, paper or research report, consider the following checklist:

1. Check unit identifiers, time periods, duplicate records, missing values and panel balance.
2. Define every variable and report its units and transformations.
3. Explain why the selected estimator fits the research question.
4. Report model-size and coefficient priors.
5. Report iterations, burn-in, random seed, chain type and diagnostics.
6. Check sampler behaviour; iteration count alone does not establish convergence.
7. Explain instrument relevance and the exclusion restriction separately.
8. Interpret PIPs as model-inclusion probabilities, not probabilities of causality.
9. Disclose relevant implementation limitations and experimental diagnostics.

---

## Getting Started

The recommended starting point is to install BMAKIT with its full dependencies and run one of the supplied demonstration scripts.

```bash
python -m pip install -e ".[full]"

python examples/bmakit_panel_example.py

python examples/bmakit_iv_example.py
```

The examples use simulated datasets and demonstrate the panel and instrumental-variable workflows.

After running the examples, replace the demonstration datasets and model specifications with the data and variables relevant to your research.

---

## Data and Privacy

The example workflows use simulated demonstration data. Application datasets used during development or replication are not required to use the package and need not be included in a public GitHub repository.

If you publish replication scripts, ensure that they do not contain confidential data. Document the expected input format and allow users to supply their own authorised copies of the data.

---

**Repository:** https://github.com/bayolad004/bmakit

**Package:** `bmakit`

**Version:** 1.0.0
