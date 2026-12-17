import numpy as np
import polars as pl
import pytest
import statsmodels.api as sm

import polars_ols as pls


@pytest.mark.parametrize("cov", ["nonrobust", "HC0", "HC1", "HC2", "HC3"])
@pytest.mark.parametrize("weighted", [True, False])
@pytest.mark.parametrize("intercept", [True, False])
def test_grouped_covariance(cov, weighted, intercept):
    rng = np.random.default_rng(40)
    x, z, noise = rng.normal(size=(3, 96))
    y = 0.2 + x - 0.4 * z + noise * (0.3 + abs(x))
    df = pl.DataFrame({"group": np.arange(len(x)) % 3, "x": x, "z": z, "y": y, "w": np.exp(z)})
    df = df.with_columns(pl.when(pl.col("x") < -1.5).then(None).otherwise(pl.col("x")).alias("x"))
    expr = pl.col("y").least_squares.ols(
        "x",
        "z",
        add_intercept=intercept,
        sample_weights="w" if weighted else None,
        null_policy="drop",
        mode="statistics",
        cov_type=cov,
        confidence_level=0.90,
    )
    for key, stats in df.lazy().group_by("group").agg(expr).collect().iter_rows():
        sample = df.filter(pl.col("group") == key).drop_nulls()
        design = sample.select("x", "z").to_numpy()
        if intercept:
            design = sm.add_constant(design, prepend=False)
        target = sample["y"].to_numpy()
        model = (
            sm.WLS(target, design, weights=sample["w"].to_numpy())
            if weighted
            else sm.OLS(target, design)
        )
        ref = model.fit(cov_type=cov, use_t=True)
        assert stats["n_obs"] == ref.nobs
        assert stats["df_model"] == ref.df_model
        assert stats["df_resid"] == ref.df_resid
        assert stats["r2"] == pytest.approx(ref.rsquared)
        assert stats["adjusted_r2"] == pytest.approx(ref.rsquared_adj)
        assert stats["f_statistic"] == pytest.approx(ref.fvalue)
        assert stats["f_p_value"] == pytest.approx(ref.f_pvalue, rel=1e-7, abs=1e-14)
        bounds = ref.conf_int(alpha=0.1)
        for name, values in [
            ("ci_lower", bounds[:, 0]),
            ("ci_upper", bounds[:, 1]),
            ("coefficients", ref.params),
            ("standard_errors", ref.bse),
            ("t_values", ref.tvalues),
            ("p_values", ref.pvalues),
        ]:
            np.testing.assert_allclose(stats[name], values, rtol=1e-8, atol=1e-12)


@pytest.mark.parametrize("cov", ["HC2", "HC3"])
def test_unit_leverage_preserves_fit(cov):
    df = pl.DataFrame({"x": [1.0, 0.0, 0.0, 0.0], "y": [4.0, 1.0, 3.0, 2.0]})

    def stats(method):
        return df.select(
            pls.compute_least_squares_from_formula("y ~ x", mode="statistics", cov_type=method)
        ).item()

    result = stats(cov)
    for key in ("coefficients", "r2", "mse", "mae"):
        assert result[key] == pytest.approx(stats("nonrobust")[key])
    for key in ("standard_errors", "t_values", "p_values"):
        assert np.isnan(result[key]).all()


def test_covariance_validation():
    with pytest.raises(ValueError, match="cov_type"):
        pls.OLSKwargs(cov_type="invalid")
    with pytest.raises(ValueError, match="OLS or WLS"):
        pl.col("y").least_squares.ridge("x", alpha=1, mode="statistics", cov_type="HC3")
    with pytest.raises(ValueError, match="mode"):
        pl.col("y").least_squares.ols("x", cov_type="HC3")


@pytest.mark.parametrize("level", [0, 1, -0.2, 1.5, np.nan])
def test_confidence_validation(level):
    with pytest.raises(ValueError, match="confidence_level"):
        pls.OLSKwargs(confidence_level=level)


def test_default_intervals_and_manual_constant():
    df = pl.DataFrame({"x": [1.0, 2.0, 5.0, 7.0, 9.0], "y": [2.0, -1.0, 3.0, 4.0, 6.0]})
    query = df.lazy().select(
        pl.col("y").least_squares.ols(
            pl.lit(1.0).alias("offset"), "x", mode="statistics", cov_type="HC3"
        )
    )
    assert query.collect_schema() == query.collect().schema
    stats = query.collect().item()
    fit = sm.OLS(df["y"].to_numpy(), sm.add_constant(df.select("x").to_numpy())).fit(
        cov_type="HC3", use_t=True
    )
    assert stats["df_model"] == 1
    assert stats["f_statistic"] == pytest.approx(fit.fvalue)
    np.testing.assert_allclose(
        np.column_stack([stats["ci_lower"], stats["ci_upper"]]), fit.conf_int()
    )


def test_intercept_only_and_empty_summary():
    df = pl.DataFrame({"y": [1.0, 2.0, 6.0]})
    expr = pl.col("y").least_squares.ols(add_intercept=True, mode="statistics", null_policy="drop")
    fit = df.select(expr).item()
    assert fit["df_model"] == 0 and fit["df_resid"] == 2
    assert np.isnan(fit["f_statistic"])
    assert np.isfinite(fit["ci_lower"]).all()
    empty = df.with_columns(y=pl.lit(None, dtype=pl.Float64)).select(expr).item()
    assert empty["n_obs"] == 0
    assert np.isnan(empty["ci_lower"]).all()
    assert np.isnan(empty["adjusted_r2"])
