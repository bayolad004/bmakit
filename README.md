# bmakit

**Bayesian model averaging for panel data**

`bmakit` is a Python package for Bayesian model averaging with panel
data. It combines three panel estimators---BACE-SDM, BMA-FLS and
BAMLE---with a Bayesian model-averaged instrumental-variable estimator
(BMA-IV).

This guide explains the purpose of each method, the data structure,
installation, basic use, output interpretation and known limitations.

## 1. Package overview

  -----------------------------------------------------------------------
  Module                  Methods                 Use
  ----------------------- ----------------------- -----------------------
  `bmakit.panel`          BACE-SDM, BMA-FLS,      Dynamic and growth-type
                          BAMLE                   panel models

  `bmakit.iv`             BMA-IV                  Models with potentially
                                                  endogenous explanatory
                                                  variables and
                                                  instruments
  -----------------------------------------------------------------------

Import the package with:

``` python
import bmakit as bk
```

Choose BACE-SDM, BMA-FLS or BAMLE for panel model averaging. Choose
BMA-IV when your research design includes potentially endogenous
regressors and candidate instruments. These methods have different
assumptions and are not interchangeable.

## 2. Installation

Run from the project directory:

``` bash
pip install -e .
```

This installs the core dependencies, `numpy` and `scipy`.

For the example scripts, which use pandas, matplotlib and Excel input files, install the full dependencies:

``` bash
pip install -e ".[full]"
```

## 3. Recommended workflow: long-format panel data

The recommended interface uses variable names rather than numeric column
positions. Your data should be a long-format table: one row per unit and
period.

Example structure:

  country     year   growth   invest   school   trade
  --------- ------ -------- -------- -------- -------
  A           2001      2.1     18.4      6.2    35.0
  A           2002      2.4     19.0      6.4    36.1
  B           2001      1.8     15.2      5.9    28.0
  B           2002      2.0     15.8      6.0    29.5

The values are illustrative. Replace the names with the columns in your
own dataset.

### Data requirements

-   Each row represents one unit in one period.
-   Each unit-period combination must be unique.
-   The panel must be balanced by default: every unit must have the same
    periods.
-   Estimation variables must have usable values; rows with missing
    values are dropped and counted.
-   For BAMLE, each time-invariant `z` variable must be constant within
    a unit.

The data layer sorts by unit and time, checks duplicate unit-period
records, builds a lag when requested, and reports dropped observations.
An unbalanced panel causes a clear error by default. Use
`balanced="drop"` to retain units sharing the most common set of
periods.

### Estimate a panel model

``` python
import pandas as pd
import bmakit as bk

df = pd.read_csv("mydata.csv")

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

res = bk.fit(df, spec)
print(res.summary())
```

Change the variable names and settings to match your research design.

### `PanelSpec` settings

  -----------------------------------------------------------------------
  Setting                             Meaning
  ----------------------------------- -----------------------------------
  `y`                                 Dependent-variable column

  `id`                                Unit identifier, such as country,
                                      firm or person

  `time`                              Time-period column

  `x`                                 Candidate time-varying regressors;
                                      list or space-separated string

  `lag`                               `"auto"` creates a lag of `y`; an
                                      existing column name uses that
                                      column; `None` means no lag

  `method`                            `"bace"`, `"fls"` or `"bamle"`

  `prior_mean_model_size`             Prior expected number of included
                                      regressors

  `random_theta`                      `True` selects the random-θ prior;
                                      fixed and random-θ priors are
                                      supported

  `nloop`                             Number of sampler iterations

  `burnin`                            Initial iterations discarded before
                                      posterior summaries

  `seed`                              Random seed
  -----------------------------------------------------------------------

Save and reload a specification:

``` python
spec.to_json("spec.json")
spec2 = bk.PanelSpec.from_json("spec.json")
```

### Inspect results

``` python
print(res.summary())
table = res.to_dataframe()
print(res.top(5))
res.plot_pip()
```

`summary()` prints the estimation settings and posterior results.
`to_dataframe()` returns a table, `top(5)` displays leading variables,
and `plot_pip()` plots posterior inclusion probabilities.

## 4. How to read panel-model results

Bayesian model averaging evaluates many candidate combinations of
explanatory variables. The main output measures are:

  -----------------------------------------------------------------------
  Measure                             Meaning
  ----------------------------------- -----------------------------------
  Posterior inclusion probability     Posterior probability that a
  (PIP)                               variable is included in the model

  Posterior mean                      Model-averaged coefficient estimate

  Posterior standard deviation        Posterior uncertainty around the
                                      coefficient

  t-statistic                         Reported posterior mean divided by
                                      posterior standard deviation

  Posterior mean model size           Average number of regressors
                                      included in sampled models

  Acceptance rate                     Share of proposed sampler moves
                                      accepted
  -----------------------------------------------------------------------

A PIP near 1 indicates strong posterior support for including a variable
under the specified model and priors. A PIP near 0 indicates little
support for inclusion. A PIP is not the probability that a variable has
a causal effect.

The coefficient sign indicates the direction of the estimated
association, given the model and variable coding. Its substantive size
depends on the variables' units and transformations. Do not describe a
coefficient as an elasticity unless the model uses transformations that
justify that interpretation.

A large absolute t-statistic means the posterior mean is large relative
to its posterior standard deviation. Interpret it together with the PIP,
model specification and research design.

## 5. BMA-IV: potentially endogenous regressors

Use BMA-IV when some explanatory variables may be endogenous---for
example, when they may be jointly determined with the outcome or
correlated with the model error---and you have candidate instruments.

BMA-IV considers alternative choices of regressors, instruments and
exogeneity classifications.

### Long-format BMA-IV example

``` python
import pandas as pd
import bmakit as bk

bd = pd.read_csv("your_iv_data.csv")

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

print(iv.summary())
print(iv.tables()["endogenous"])
```

The names shown are those used in the example application. Replace them
with the corresponding columns in your own dataset.

### BMA-IV inputs

  -----------------------------------------------------------------------
  Input                               Meaning
  ----------------------------------- -----------------------------------
  `y`                                 Dependent variable

  `id`                                Unit identifier

  `time`                              Time-period identifier

  `endog`                             Candidate regressors that may be
                                      endogenous

  `exog`                              Regressors treated as exogenous

  `instruments`                       Candidate instrumental variables

  `gmm`                               GMM-style instrument settings for
                                      specified variables and lag choices

  `time_dummies`                      Period indicators; `"auto"`
                                      requests automatic time indicators
  -----------------------------------------------------------------------

### Reading BMA-IV output

The BMA-IV output is divided into three groups.

**Exogenous variables:** reports posterior inclusion probabilities,
posterior means and posterior quantiles for variables treated as
exogenous. Period indicators may also appear here.

**Endogenous variables:** reports two distinct probabilities:

-   `pr_nonzero`: probability that the coefficient is nonzero.
-   `pr_endogenous`: probability that the variable is classified as
    endogenous.

These answer different questions. A variable may have a high probability
of a nonzero coefficient but a low probability of being endogenous. The
posterior mean and quantiles describe the coefficient distribution. If
an interval includes zero, its sign is uncertain at that interval level.

**Instruments:** `prob_used` reports how often an instrument is selected
in the model search. Frequent selection does not prove instrument
validity. The researcher must separately justify:

1.  **Relevance:** the instrument helps explain the endogenous
    regressor.
2.  **Exclusion:** the instrument affects the outcome only through the
    endogenous regressor, conditional on the model.

Instrument-selection probability is not a test of either assumption.

## 6. Lower-level array interface

The package also supports direct estimation from a numeric array. This
interface is intended for replication scripts and users who already know
the numerical column positions. Most users should start with the
long-format interface.

``` python
from bmakit import BMAConfig, run_bace_sdm, simulate_growth_panel

sim = simulate_growth_panel(n=80, t=8, kx=8, kz=3, seed=1)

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

res = run_bace_sdm(cfg)
```

### Array layout rules

-   The panel must be balanced.
-   Arrange rows in **unit-major order**: all periods for unit 1, then
    all periods for unit 2, and so on.
-   Values must be numeric, with no missing values in variables used by
    the estimator.
-   `data=` accepts an array or DataFrame.
-   `data_path=` accepts a CSV or whitespace-delimited file.
-   Use `skiprows=` if the input file has a header.

Time effects are removed by cross-sectional demeaning. Unit effects are
removed by orthogonal deviations for BACE and BAMLE, or by the within
transformation for FLS.

## 7. Examples and tests

The `examples/` folder contains two ready-to-run workflows using
simulated Excel datasets:

| File | Dataset | Purpose |
|---|---|---|
| `bmakit_panel_example.py` | `panel_data.xlsx` | Estimates BACE-SDM, BMA-FLS and BAMLE using `PanelSpec`. |
| `bmakit_iv_example.py` | `bmakit_iv.xlsx` | Estimates BMA-IV using `IVSpec`, with endogenous regressors, exogenous regressors and candidate instruments. |

The Excel files contain simulated demonstration data. They are separate
from any original or confidential research dataset.

### Run the examples

Install the package and the dependencies used by the examples:

```bash
pip install -e ".[full]"
```

Place each script and its corresponding Excel workbook in the same
`examples/` folder:

```text
examples/
├── bmakit_panel_example.py
├── panel_data.xlsx
├── bmakit_iv_example.py
└── bmakit_iv.xlsx
```

Run either example from the project root:

```bash
python examples/bmakit_panel_example.py
python examples/bmakit_iv_example.py
```

Each script locates its workbook relative to the script location and
creates its output directory automatically. The panel example writes
results to `examples/output_panel/`; the IV example writes results to
`examples/output_iv/`.

The panel example saves estimation summaries, model-result tables, the
five leading models, specification files and posterior inclusion
probability plots for each of its three estimators. The IV example saves
the estimation summary, result tables returned by the result object and
the model specification.

If you run a script interactively in Spyder, set the working directory
to the `examples/` folder before running the entire script. The examples
expect the Excel workbooks to be in that folder.

Run the test suite:

```bash
python -m unittest discover -s tests -v
```

Tests check implementation behaviour in specified cases. Passing tests
do not establish that a user's model assumptions are correct or that
every applied model has converged.

## 8. Practical implementation details

A few implementation details affect how users specify and run models:

- BACE-SDM and BMA-FLS support specifications without a lagged dependent variable (`lag_col=None`).
- Scaling is optional. The `presets.SH_SCALE_FACTORS` preset is intended only for the corresponding SH application data; do not apply it to unrelated datasets.
- You can provide an initial model with `init_model=[...]`; otherwise, the sampler uses its default initialization.
- The panel estimators include numerical-stability and computational improvements, and validate common data and specification problems before estimation.

For the lower-level options, see the relevant configuration and function documentation in the source code.

## 9. Reference applications and estimation approach

The package's panel and IV implementations are informed by two published Bayesian model-averaging applications. The papers provide methodological and empirical reference points; they do not imply that every dataset or result will be reproduced exactly.

**Moral-Benito (2012).** The paper applies Bayesian model averaging to panel growth regressions with country-specific fixed effects, addressing both model uncertainty and endogeneity concerns. The package's panel methods provide related estimation approaches: BACE-SDM, BMA-FLS and BAMLE. Estimation involves evaluating alternative regressor combinations under specified model and coefficient priors, then summarising posterior inclusion probabilities and model-averaged coefficients.

**León-González and Montolio (2015).** The paper develops Bayesian model averaging for fixed-effects panel regressions while allowing uncertainty over explanatory variables, instruments and exogeneity restrictions. The package's BMA-IV implementation follows this general framework using model search and MCMC sampling. Its outputs summarise the posterior support for coefficients, instrument inclusion and endogenous-variable classifications.

The project may include scripts for reproducing selected comparisons with the papers. Any numerical comparison should be interpreted in light of the data, priors, instrument construction, sampler settings and simulation variation used. Replication results are not a guarantee of identical estimates in a different environment or on a different dataset.

### Data and privacy

The example workflows can be run with your own data or with simulated data where provided. Application datasets used during development or replication are not required to use the package and need not be included in a public GitHub repository. If you publish replication scripts, ensure they do not contain confidential data; document the expected input format and let users supply their own authorised copy of the data.

## 10. BMA-IV lower-level configuration

The lower-level BMA-IV API uses `BMAIVConfig` and `run_bma_iv`:

``` python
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

``` python
res["pip_v4_cold"]       # P(gamma != 0) for endogenous regressors
res["pip_exogi_cold"]    # Probability a variable is treated as endogenous
res["gamma_cold"]        # Coefficient draws
```

`summarize_policy(res)` provides the documented aid-effectiveness policy
summaries.

### Main options

  -----------------------------------------------------------------------
  Option                              Meaning
  ----------------------------------- -----------------------------------
  `g_prior`                           `"fixed"` or `"beta"`

  `model_prior`                       `"flat"` or `"beta_binomial"`

  `thin_coefficients`                 Save coefficient draws every k
                                      iterations to reduce computation
                                      time

  `instrument_mode`                   `"one_lag"` or `"provided"`
  -----------------------------------------------------------------------

The fixed `g` prior uses `g=N^potencia`, as in `returns3_5_Rodney_new`.
The beta option uses the beta hyper-prior described in the project
notes. The beta-binomial model prior follows the documented Ley-Steel
form and the GAUSS expression noted in the source. With random `g`,
convergence diagnostics fix `g` and `g_e` at their posterior medians, as
described in the GAUSS README.

The `gmm_style_data(base, individual, period, gdp, eda)` function
constructs the 35 GMM-style instruments described in
`Create_GMM_Inst.do`.

### Implemented components

The IV port includes forward orthogonal deviations; lagged `y2` and
initial-GDP instruments or supplied instruments; `AdaptData`, `Johan3`,
`BayesCalcu`, `Todasexo`, `BayesFull` and `evaluate`; the three model
moves for instruments, regressors and gamma/exogeneity indicators;
restrictions R1--R3; cold-chain MC3; and cold-chain convergence
diagnostics.

### Known BMA-IV limitations

**Hot-chain diagnostics are experimental.** `bmakit.convergence_hot` and
`bmakit.total_visited_probability_hot` port the GAUSS `Converg_Hot` and
`Total_Prob_Hot` routines using Chib's method. The current results have
been inconsistent in some tests. On the BD data, the reported
correlation is near zero, while the paper reports a value above 0.86.

Therefore: - Do not use these hot-chain diagnostic functions as proof of
convergence. - Run multiple chains with different seeds. - Compare
posterior summaries and model visit frequencies across chains. - The
cold-chain diagnostics from `diagnostics=True` are documented as
reliable.

Other features not implemented: - The gamma-prior alternative described
for `returns_Steel`; the beta hyper-prior is the available baseline. -
The hot1/hot2 three-temperature variant, which is commented out in the
GAUSS code. - Policy summaries beyond `gA`, `gAP`, `gP` and `gInitial`.

The port follows the GAUSS code as written, including two details
flagged for review against the original source: the expression
`SB4=(DAIM-1-SM4)/SM1` uses `SM1` where `SM4` may have been intended;
and an assignment in `BayesHotCold` overwrites the gamma-block part of
`dif2`. As in the GAUSS code, `(g, g_e)` are resampled only in the cold
state, and exogeneity indicators change only in the cold state.

### Cold and hot-cold chains

-   `chain="cold"` runs the analytic cold chain. It is faster and
    deterministic given the model; coefficient draws use the
    conditional-t approximation.
-   `chain="hotcold"` runs the full sampler described in the paper. It
    uses Gibbs sampling for `(gamma, Sigma, Pi_X, pi00)` in the hot
    state, model moves scored by the marginal likelihood conditional on
    `Sigma`, and Metropolis switches between states.

When the hot-cold chain is run, results are stored under keys ending in
`_hot` and `_cold`. `marginal_impacts(res)` uses the hot chain when it
is available.

## 11. Verification and what it does not prove

The tests check, among other things:

-   The orthogonal-deviation routine against its mathematical
    definition.
-   Invariance of the log marginal likelihood to variable ordering.
-   Whether the true model is preferred to deliberately incorrect models
    in clean simulated IV systems.
-   Whether endogeneity classification behaves as expected in simulated
    cases.
-   Whether the endogeneity Bayes factor tracks a classical
    control-function statistic.
-   Whether the posterior mean of gamma at the favoured model matches
    2SLS in the tested setup.
-   Agreement between model visit frequencies and analytic model
    probabilities in the documented application-data test.

These tests support the implementation in the tested situations. They do
not prove that every applied model is correctly specified, that
instruments are valid, or that every chain has converged.

The documented comparisons are against published paper results. Exact
agreement with the original GAUSS output has not been established. For a
closer implementation check, compare `evaluate_model(cfg, {...})` with
the corresponding GAUSS `evaluate(...)` result using the same authorised
input data and specification.

## 12. Before reporting results

Use this checklist before presenting estimates in a thesis, paper or
report:

1.  Check unit identifiers, time periods, duplicate records, missing
    values and panel balance.
2.  Define every variable and report its units and transformations.
3.  Explain why the selected estimator fits the research question.
4.  Report model-size and coefficient priors.
5.  Report iterations, burn-in, random seed, chain type and diagnostics.
6.  Check sampler behaviour; iteration count alone does not establish
    convergence.
7.  Explain instrument relevance and the exclusion restriction
    separately.
8.  Interpret PIPs as model-inclusion probabilities, not probabilities
    of causality.
9. Disclose relevant implementation limitations and experimental
   diagnostics.

## 13. Project structure

``` text
bmakit/
├── pyproject.toml
├── README.md
├── bmakit/
│   ├── __init__.py
│   ├── simulate.py
│   ├── panel/     # config, data, BACE, FLS, BAMLE, results, presets
│   └── iv/        # config, data, linear algebra, model, likelihood,
│   │              # sampler, diagnostics, policy, runner
├── examples/
│   ├── bmakit_panel_example.py
│   ├── panel_data.xlsx
│   ├── bmakit_iv_example.py
│   └── bmakit_iv.xlsx
└── tests/
    └── test_bmakit.py
```

## 14. Quick reference

  -------------------------------------------------------------------------------
  Task                                Use
  ----------------------------------- -------------------------------------------
  Estimate a panel model by variable  `PanelSpec` and `bk.fit(df, spec)`
  name                                

  Create a dependent-variable lag     `lag="auto"`

  Run BACE-SDM                        `method="bace"`

  Run BMA-FLS                         `method="fls"`

  Run BAMLE                           `method="bamle"`

  Estimate with potentially           `IVSpec` and `bk.fit(data, iv_spec)`
  endogenous regressors               

  Use numeric arrays                  `BMAConfig` or `BMAIVConfig`

  View posterior results              `res.summary()` or `res.to_dataframe()`

  Plot panel PIPs                     `res.plot_pip()`

  Run tests                           `python -m unittest discover -s tests -v`
  -------------------------------------------------------------------------------

**Recommended first step:** run
`examples/bmakit_panel_example.py` or
`examples/bmakit_iv_example.py` with the supplied simulated dataset
to see the corresponding workflow. Then adapt the specification and
input data to your research question.

## 15. References

Moral-Benito, E. (2012). Determinants of economic growth: A Bayesian panel data approach. *The Review of Economics and Statistics*, 94(2), 566–579. https://doi.org/10.1162/REST_a_00154

León-González, R., & Montolio, D. (2015). Endogeneity and panel data in growth regressions: A Bayesian model averaging approach. *Journal of Macroeconomics*, 46, 23–39. https://doi.org/10.1016/j.jmacro.2015.07.003
