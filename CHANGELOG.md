# Changelog

User-visible changes since 1.0 are listed here, newest first.
[Earlier releases and tags](https://github.com/azmyrajab/polars_ols/tags)

<!-- Add user-visible changes under Unreleased. When tagging, move them to a
dated version, update the comparison link and refresh the README upgrade notes. -->

## [Unreleased]

## [1.2.0] – 2026-12-17

### Added

- OLS and WLS now support heteroskedasticity-robust standard errors in
  `mode="statistics"` via `cov_type="HC0"`, `"HC1"`, `"HC2"` or `"HC3"`
  ([#40](https://github.com/azmyrajab/polars_ols/issues/40)).
  The default remains `"nonrobust"`. The choice affects standard errors,
  t-values and p-values. Coefficients and fit metrics stay the same.
- Statistics include observation count, model and residual degrees of freedom,
  adjusted R², and a joint F-test for OLS and WLS. Robust fits use a Wald F-test.
- Added two-sided coefficient confidence intervals (`ci_lower`, `ci_upper`).
  Set `confidence_level` to change the 95% default. Ridge intervals are approximate.

### Changed

- OLS and WLS fits without a nonzero constant column use uncentered R².
  This changes previously reported R² for those fits.

## [1.1.0] – 2026-12-16

First [1.x release on PyPI](https://pypi.org/project/polars-ols/1.1.0/).
If upgrading from 0.x, check the requirements under 1.0.0 below.

### Changed

- Unconstrained Ridge leaves automatically added intercepts unpenalized,
  including for weighted, formula, rolling and multi-target fits. Pass
  `penalize_intercept=True` to restore the previous behavior. Explicit
  constant columns still receive the penalty ([#49](https://github.com/azmyrajab/polars_ols/issues/49)).
- Statistics for rank-deficient OLS and WLS groups retain minimum-norm
  coefficients. Undefined inference returns `NaN` so other groups can finish
  ([#46](https://github.com/azmyrajab/polars_ols/issues/46)).
- Negative and non-finite sample weights raise an error. Zero-weight rows
  still receive predictions.

### Fixed

- Corrected Ridge residual degrees of freedom and coefficient covariance
  ([#47](https://github.com/azmyrajab/polars_ols/issues/47)).
- Fixed rolling window expiry across missing observations and recovery
  after singular windows. Recursive predictions now respect the supplied prior.
- Corrected positive Ridge penalty scaling, active-set convergence and handling
  of zero-valued features in Lasso.
- Fixed formula intercept parsing, scalar feature broadcasting and lazy output
  schemas for integer inputs.

## [1.0.0] – 2026-12-16

GitHub tag only. Install 1.1.0 or later from PyPI.

### Changed

- Requires Python 3.11+ and Polars 2.2 or later in the 2.x series.
  Users on older environments can stay on the 0.x series.
- Switched to stable Rust and a common faer SVD implementation across platforms.

[Unreleased]: https://github.com/azmyrajab/polars_ols/compare/v1.2.0...main
[1.2.0]: https://github.com/azmyrajab/polars_ols/releases/tag/v1.2.0
[1.1.0]: https://github.com/azmyrajab/polars_ols/releases/tag/v1.1.0
[1.0.0]: https://github.com/azmyrajab/polars_ols/releases/tag/v1.0.0
