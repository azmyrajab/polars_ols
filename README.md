# Polars OLS

Fit linear models directly in Polars expressions, including grouped, rolling
and recursive regressions. The solvers run in Rust.

[Changelog](https://github.com/azmyrajab/polars_ols/blob/main/CHANGELOG.md) · [Releases](https://github.com/azmyrajab/polars_ols/releases) · [PyPI](https://pypi.org/project/polars-ols/)

### New in 1.2.0

Use `mode="statistics"` for model summaries and coefficient confidence intervals.
OLS and WLS support robust standard errors with `cov_type="HC3"` or HC0–HC2.
**OLS and WLS without a constant column now report uncentered R².**

### Upgrading to 1.x

You need **Python 3.11+** and **Polars >=2.2,<3**. In 1.1.0, unconstrained
Ridge leaves automatically added intercepts unpenalized by default. Pass
`penalize_intercept=True` to reproduce earlier results. The
[1.1.0 release notes](https://github.com/azmyrajab/polars_ols/releases/tag/v1.1.0)
also cover corrections to statistics and rolling fits.

### Why?

1. **High Performance**: implementations are written in rust and make use of the Rust linear algebra libraries faer and ndarray. See [benchmark](#benchmark) section.
2. **Polars Integration**: avoids unnecessary conversions from lazy to eager mode and to external libraries (e.g. numpy, sklearn) to do simple linear regressions.
Chain least squares formulae like any other expression in polars.
3. **Efficient Implementations**:
   - Numerically stable algorithms are chosen where appropriate (e.g. SVD, QR).
   - Flexible model specification allows arbitrary combination of sample weighting, L1/L2 regularization, & non-negativity constraints on parameters.
   - Efficient rank-1 update algorithms used for moving window regressions.
4. **Easy Parallelism**: Computing OLS predictions, in parallel, across groups can not be easier: call `.over()` or `group_by` just like any other polars' expression and benefit from full Rust parallelism.
5. **Formula API**: supports building models via patsy syntax: `y ~ x1 + x2 + x3:x4 -1` (like statsmodels) which automatically converts to equivalent polars expressions.

Installation
------------

Use the 0.x releases for older environments. Install `polars-ols[formula]` to use Patsy formulas.

All platforms now use faer for SVD. The benchmark results below predate this change.
To build from source, install stable Rust and run `make install test`.

Install the extension with pip
```console
pip install polars-ols
```

API & Examples
------------

Importing `polars_ols` will register the namespace `least_squares` provided by this package.
You can build models either by either specifying polars expressions (e.g. `pl.col(...)`) for your targets and features or using
the formula api (patsy syntax). All models support the following general (optional) arguments:
- `mode` - a literal which determines the type of output produced by the model
- `null_policy` - a literal which determines how to deal with missing data
- `add_intercept` - a boolean specifying if an intercept feature should be added to the features
- `sample_weights` - a column or expression providing finite, non-negative weights.
  A zero-weight row contributes nothing to the least-squares objective. Predictions
  still use the original feature values on that row.

Remaining parameters are model specific, for example `alpha` penalty parameter used by regularized least squares models.

See below for basic usage examples.
Please refer to the [tests](./tests/test_ols.py) or [demo notebook](./notebooks/polars_ols_demo.ipynb) for detailed examples.

```python
import polars as pl
import polars_ols as pls  # registers 'least_squares' namespace

df = pl.DataFrame(
    {
        "y": [1.16, -2.16, -1.57, 0.21, 0.22, 1.6, -2.11, -2.92, -0.86, 0.47],
        "x1": [0.72, -2.43, -0.63, 0.05, -0.07, 0.65, -0.02, -1.64, -0.92, -0.27],
        "x2": [0.24, 0.18, -0.95, 0.23, 0.44, 1.01, -2.08, -1.36, 0.01, 0.75],
        "group": [1, 1, 1, 1, 1, 2, 2, 2, 2, 2],
        "weights": [0.34, 0.97, 0.39, 0.8, 0.57, 0.41, 0.19, 0.87, 0.06, 0.34],
    }
)

lasso_expr = (
    pl.col("y").least_squares.lasso("x1", "x2", alpha=0.0001, add_intercept=True).over("group")
)
wls_expr = pls.compute_least_squares_from_formula(
    "y ~ x1 + x2 -1", sample_weights=pl.col("weights")
)

predictions = df.with_columns(
    lasso_expr.round(2).alias("predictions_lasso"), wls_expr.round(2).alias("predictions_wls")
)

print(predictions.head(5))
```
```
shape: (5, 7)
┌───────┬───────┬───────┬───────┬─────────┬───────────────────┬─────────────────┐
│ y     ┆ x1    ┆ x2    ┆ group ┆ weights ┆ predictions_lasso ┆ predictions_wls │
│ ---   ┆ ---   ┆ ---   ┆ ---   ┆ ---     ┆ ---               ┆ ---             │
│ f64   ┆ f64   ┆ f64   ┆ i64   ┆ f64     ┆ f64               ┆ f64             │
╞═══════╪═══════╪═══════╪═══════╪═════════╪═══════════════════╪═════════════════╡
│ 1.16  ┆ 0.72  ┆ 0.24  ┆ 1     ┆ 0.34    ┆ 0.97              ┆ 0.93            │
│ -2.16 ┆ -2.43 ┆ 0.18  ┆ 1     ┆ 0.97    ┆ -2.23             ┆ -2.18           │
│ -1.57 ┆ -0.63 ┆ -0.95 ┆ 1     ┆ 0.39    ┆ -1.54             ┆ -1.54           │
│ 0.21  ┆ 0.05  ┆ 0.23  ┆ 1     ┆ 0.8     ┆ 0.29              ┆ 0.27            │
│ 0.22  ┆ -0.07 ┆ 0.44  ┆ 1     ┆ 0.57    ┆ 0.37              ┆ 0.36            │
└───────┴───────┴───────┴───────┴─────────┴───────────────────┴─────────────────┘
```

The `mode` parameter is used to set the type of the output returned by all methods (`"predictions", "residuals", "coefficients", "statistics"`).
It defaults to returning predictions matching the input's length.
Note that `"statistics"` is currently only supported for OLS/WLS/Ridge models.

In case `"coefficients"` is set the output is a [polars Struct](https://docs.pola.rs/user-guide/expressions/structs/) with coefficients as values and feature names as fields.
It's output shape 'broadcasts' depending on context, see below:

```python
coefficients = df.select(
    pl.col("y").least_squares.from_formula("x1 + x2", mode="coefficients").alias("coefficients")
)

coefficients_group = df.select(
    "group",
    pl.col("y")
    .least_squares.from_formula("x1 + x2", mode="coefficients")
    .over("group")
    .alias("coefficients_group"),
).unique(maintain_order=True)

print(coefficients)
print(coefficients_group)
```
```
shape: (1, 1)
┌──────────────────────────────┐
│ coefficients                 │
│ ---                          │
│ struct[3]                    │
╞══════════════════════════════╡
│ {0.977375,0.987413,0.000757} │  # <--- coef for x1, x2, and intercept added by formula API
└──────────────────────────────┘
shape: (2, 2)
┌───────┬───────────────────────────────┐
│ group ┆ coefficients_group            │
│ ---   ┆ ---                           │
│ i64   ┆ struct[3]                     │
╞═══════╪═══════════════════════════════╡
│ 1     ┆ {0.995157,0.977495,0.014344}  │
│ 2     ┆ {0.939217,0.997441,-0.017599} │  # <--- (unique) coefficients per group
└───────┴───────────────────────────────┘
```

For dynamic models (like `rolling_ols`) or if in a `.over`, `.group_by`, or `.with_columns` context, the
coefficients will take the shape of the data it is applied on. For example:

```python
coefficients = df.with_columns(
    pl.col("y")
    .least_squares.rls(pl.col("x1"), pl.col("x2"), mode="coefficients")
    .over("group")
    .alias("coefficients")
)

print(coefficients.head())
```
```
shape: (5, 6)
┌───────┬───────┬───────┬───────┬─────────┬─────────────────────┐
│ y     ┆ x1    ┆ x2    ┆ group ┆ weights ┆ coefficients        │
│ ---   ┆ ---   ┆ ---   ┆ ---   ┆ ---     ┆ ---                 │
│ f64   ┆ f64   ┆ f64   ┆ i64   ┆ f64     ┆ struct[2]           │
╞═══════╪═══════╪═══════╪═══════╪═════════╪═════════════════════╡
│ 1.16  ┆ 0.72  ┆ 0.24  ┆ 1     ┆ 0.34    ┆ {1.235503,0.411834} │
│ -2.16 ┆ -2.43 ┆ 0.18  ┆ 1     ┆ 0.97    ┆ {0.963515,0.760769} │
│ -1.57 ┆ -0.63 ┆ -0.95 ┆ 1     ┆ 0.39    ┆ {0.975484,0.966029} │
│ 0.21  ┆ 0.05  ┆ 0.23  ┆ 1     ┆ 0.8     ┆ {0.975657,0.953735} │
│ 0.22  ┆ -0.07 ┆ 0.44  ┆ 1     ┆ 0.57    ┆ {0.97898,0.909793}  │
└───────┴───────┴───────┴───────┴─────────┴─────────────────────┘
```

For OLS, WLS and Ridge, use `mode="statistics"` to get fit metrics and coefficient statistics.

**Model summaries and confidence intervals**

The statistics struct includes the following fields in addition to the fitted
coefficients, error metrics and coefficient tests.

| Field | Meaning |
| --- | --- |
| `n_obs` | Number of rows used after null handling, including zero-weight rows |
| `df_model` | Design rank excluding a nonzero constant column |
| `df_resid` | Residual degrees of freedom, effective for Ridge |
| `adjusted_r2` | R² adjusted for residual degrees of freedom |
| `f_statistic`, `f_p_value` | Joint test that all nonconstant coefficients are zero |
| `ci_lower`, `ci_upper` | Two-sided coefficient interval bounds in `feature_names` order |

Intervals default to 95%. Set `confidence_level` to a fraction strictly between
zero and one. OLS and WLS use centered R² when the design includes a nonzero
constant column and uncentered R² otherwise. The default covariance gives
the classical F-test. Robust covariance gives a joint Wald F-test.

**Robust standard errors for OLS and WLS**

```python
df.select(
    pl.col("y").least_squares.ols(
        "x1", "x2", add_intercept=True, mode="statistics", cov_type="HC3", confidence_level=0.90
    )
)
```

Choose `HC0` for the basic residual-based estimator, `HC1` for a degrees-of-freedom
correction, or `HC2` and `HC3` for leverage corrections. The default is
`nonrobust`. P-values use a Student t distribution with residual degrees of
freedom, matching statsmodels with `use_t=True`. If an observation has unit
leverage, HC2 and HC3 return `NaN` for inference while preserving the fit.

**Ridge statistics**

For unconstrained Ridge, `add_intercept=True` now leaves the automatically added
intercept unpenalized, including in formulas, weighted fits, multi-target fits
and rolling windows. To reproduce the previous behavior, pass
`penalize_intercept=True` to `.ridge()` or set it in `OLSKwargs` or
`RollingKwargs`. Explicit feature columns, including a manually supplied
constant, still receive the penalty. Lasso, elastic net and constrained fits
retain their existing behavior.

For Ridge, the residual degrees of freedom are `n - tr(H)`, where
`H = X A Xᵀ` and `A = (XᵀX + αP)⁻¹`. The diagonal penalty matrix `P` has ones for penalized
features and zero for an unpenalized intercept. The estimated coefficient covariance is
`(RSS / (n - tr(H))) A XᵀX A`. For weighted fits, these expressions use the
weight-scaled design and response. Ridge t-values, p-values and confidence
intervals are approximate because regularization biases the estimates.
Ridge returns `NaN` for `df_model`, adjusted R² and the F-test fields.

In grouped regressions, a group with a constant response gets `NaN` for R² and
coefficient inference (standard errors, t-values and p-values). Rank-deficient
OLS and WLS fits return minimum-norm coefficients. Their inference fields are
`NaN`, as are those of fits with no residual degrees of freedom. Groups with no
rows left after filtering get `n_obs=0` and `NaN` for the estimates. Other groups are
evaluated normally.

```python
statistics = (
    df.select(
        pl.col("y").least_squares.ols(pl.col("x1", "x2"), mode="statistics", add_intercept=True)
    )
    .unnest("statistics")
    .select(
        "r2",
        "mae",
        "mse",
        "feature_names",
        "coefficients",
        "standard_errors",
        "t_values",
        "p_values",
    )
    .explode(["feature_names", "coefficients", "standard_errors", "t_values", "p_values"])
)

print(statistics)
```
```
shape: (3, 8)
┌─────────┬──────────┬─────────┬──────────────┬──────────────┬─────────────┬───────────┬───────────┐
│ r2      ┆ mae      ┆ mse     ┆ feature_name ┆ coefficients ┆ standard_er ┆ t_values  ┆ p_values  │
│ ---     ┆ ---      ┆ ---     ┆ s            ┆ ---          ┆ rors        ┆ ---       ┆ ---       │
│ f64     ┆ f64      ┆ f64     ┆ ---          ┆ f64          ┆ ---         ┆ f64       ┆ f64       │
│         ┆          ┆         ┆ str          ┆              ┆ f64         ┆           ┆           │
╞═════════╪══════════╪═════════╪══════════════╪══════════════╪═════════════╪═══════════╪═══════════╡
│ 0.99631 ┆ 0.061732 ┆ 0.00794 ┆ x1           ┆ 0.977375     ┆ 0.037286    ┆ 26.212765 ┆ 3.0095e-8 │
│ 0.99631 ┆ 0.061732 ┆ 0.00794 ┆ x2           ┆ 0.987413     ┆ 0.037321    ┆ 26.457169 ┆ 2.8218e-8 │
│ 0.99631 ┆ 0.061732 ┆ 0.00794 ┆ const        ┆ 0.000757     ┆ 0.037474    ┆ 0.02021   ┆ 0.98444   │
└─────────┴──────────┴─────────┴──────────────┴──────────────┴─────────────┴───────────┴───────────┘
```

Finally, for convenience, in order to compute out-of-sample predictions you can use:
```least_squares.{predict, predict_from_formula}```. This saves you the effort of un-nesting the coefficients and doing the dot product in
python and instead does this in Rust, as an expression. Usage is as follows:

```python
df_test.select(pl.col("coefficients_train").least_squares.predict(pl.col("x1"), pl.col("x2")).alias("predictions_test"))
```


Supported Models
------------

Currently, this extension package supports the following variants:
- Ordinary Least Squares: ```least_squares.ols```
- Weighted Least Squares: ```least_squares.wls```
- Regularized Least Squares (Lasso / Ridge / Elastic Net) ```least_squares.{lasso, ridge, elastic_net}```
- Non-negative Least Squares: ```least_squares.nnls```
- Multi-target Least Squares:  ```least_squares.multi_target_ols```

As well as efficient implementations of moving window models:
- Recursive Least Squares: ```least_squares.rls```
- Rolling / Expanding Window OLS: ```least_squares.{rolling_ols, expanding_ols}```

An arbitrary combination of sample_weights, L1/L2 penalties, and non-negativity constraints can be specified with
the ```least_squares.from_formula``` and ```least_squares.least_squares``` entry-points.

Solve Methods
------------

`polars-ols` provides a choice over multiple supported numerical approaches per model (via `solve_method` flag),
with implications on performance vs numerical accuracy. These choices are exposed to the user for full control,
however, if left unspecified the package will choose a reasonable default depending on context.

For example, if you know you are dealing with highly collinear data, with unregularized OLS model, you may want to
explicitly set `solve_method="svd"` so that the minimum norm solution is obtained.
OLS also falls back to SVD when QR, Cholesky or LU detects a singular design.

For rolling fits, `null_policy="drop_window"` counts valid observations inside the
current fixed window. With `null_policy="drop"`, the window contains the most
recent valid observations. Coefficients remain null until `min_periods` is met,
then carry forward if a later window has too few valid rows.

Recursive fits accept a scalar `initial_state_mean` for all coefficients or a list
with one entry per feature, including the intercept last when added automatically.

Benchmark
------------
The usual caveats of benchmarks apply here, but the below should still be indicative of the
type of performance improvements to expect when using this package.

This benchmark was run on randomly generated data with [pyperf](https://github.com/psf/pyperf) on my Apple M2 Max macbook
(32GB RAM, MacOS Sonoma 14.2.1). See [benchmark.py](./tests/benchmark.py) for implementation.

<a id="bennchmark"></a>

### n_samples=2_000, n_features=5
| Model                   | polars_ols         | Python Benchmark   | Benchmark Type     | Speed-up vs Python Benchmark |
|-------------------------|--------------------|--------------------|--------------------|------------------------------|
| Least Squares (QR)      | 195 µs ± 6 µs      | 466 µs ± 104 µs    | Numpy (QR)         | 2.4x                         |
| Least Squares (SVD)     | 247 µs ± 5 µs      | 395 µs ± 69 µs     | Numpy (SVD)        | 1.6x                         |
| Ridge (Cholesky)        | 171 µs ± 8 µs      | 1.02 ms ± 0.29 ms  | Sklearn (Cholesky) | 5.9x                         |
| Ridge (SVD)             | 238 µs ± 7 µs      | 1.12 ms ± 0.41 ms  | Sklearn (SVD)      | 4.7x                         |
| Weighted Least Squares  | 334 µs ± 13 µs     | 2.04 ms ± 0.22 ms  | Statsmodels        | 6.1x                         |
| Elastic Net (CD)        | 227 µs ± 7 µs      | 1.18 ms ± 0.19 ms  | Sklearn            | 5.2x                         |
| Recursive Least Squares | 1.12 ms ± 0.23 ms  | 18.2 ms ± 1.6 ms   | Statsmodels        | 16.2x                        |
| Rolling Least Squares   | 1.99 ms ± 0.03 ms  | 22.1 ms ± 0.2 ms   | Statsmodels        | 11.1x                        |

### n_samples=10_000, n_features=100
| Model                   | polars_ols         | Python Benchmark          | Benchmark Type        | Speed-up vs Python Benchmark |
|-------------------------|--------------------|---------------------------|-----------------------|------------------------------|
| Least Squares (QR)      | 17.6 ms ± 0.3 ms  | 44.4 ms ± 9.3 ms          | Numpy (QR)            | 2.5x                         |
| Least Squares (SVD)     | 23.8 ms ± 0.2 ms  | 26.6 ms ± 5.5 ms          | Numpy (SVD)           | 1.1x                         |
| Ridge (Cholesky)        | 5.36 ms ± 0.16 ms | 475 ms ± 71 ms            | Sklearn (Cholesky)    | 88.7x                        |
| Ridge (SVD)             | 30.2 ms ± 0.4 ms | 400 ms ± 48 ms            | Sklearn (SVD)         | 13.2x                        |
| Weighted Least Squares  | 18.8 ms ± 0.3 ms | 80.4 ms ± 12.4 ms         | Statsmodels           | 4.3x                         |
| Elastic Net (CD)        | 22.7 ms ± 0.2 ms | 138 ms ± 27 ms            | Sklearn               | 6.1x                         |
| Recursive Least Squares | 270 ms ± 53 ms   | 57.8 sec ± 43.7 sec       | Statsmodels           | 1017.0x                      |
| Rolling Least Squares   | 371 ms ± 13 ms   | 4.41 sec ± 0.17 sec       | Statsmodels           | 11.9x                        |

- Numpy's `lstsq` (uses divide-and-conquer SVD) is already a highly optimized call into LAPACK and so the scope for speed-up is relatively limited,
and the same applies to simple approaches like directly solving normal equations with Cholesky.
- However, even in such problems `polars-ols` Rust implementations for matching numerical algorithms tend to outperform by ~2-3x
- More substantial speed-up is achieved for the more complex models by working entirely in rust
and avoiding overhead from back and forth into python.
- Expect a large additional relative order-of-magnitude speed up to your workflow if it involved repeated re-estimation of models in
(python) loops.


Credits & Related Projects
------------
- Rust linear algebra libraries [faer](https://faer-rs.github.io/getting-started.html) and [ndarray](https://docs.rs/ndarray/latest/ndarray/) support the implementations provided by this extension package
- This package was templated around the very helpful: [polars-plugin-tutorial](https://marcogorelli.github.io/polars-plugins-tutorial/)
- The python package [patsy](https://patsy.readthedocs.io/en/latest/formulas.html) is used for (optionally) building models from formulae
- Please check out the extension package [polars-ds](https://github.com/abstractqqq/polars_ds_extension) for general data-science functionality in polars

Future Work / TODOs
------------
- Support generic types, in rust implementations, so that both f32 and f64 types are recognized. Right now data is cast to f64 prior to estimation
- Add docs explaining supported models, signatures, and API
