import numpy as np
import polars as pl
import pytest
from sklearn.linear_model import Lasso, Ridge

import polars_ols as pls


@pytest.mark.parametrize("rhs", ["x - 1", "x -1", "0 + x", "x + 0"])
def test_formula_no_intercept(rhs):
    df = pl.DataFrame({"x": [1, 2, 3], "y": [3, 4, 5]})
    for expr in (
        pl.col("y").least_squares.from_formula(rhs, mode="coefficients"),
        pls.compute_least_squares_from_formula(f"y ~ {rhs}", mode="coefficients"),
    ):
        assert df.select(expr).item() == {"x": pytest.approx(26 / 14)}


def test_float_schemas_and_literal_broadcast():
    df = pl.DataFrame({"x": [1, 2, 3], "y": [3, 4, 5]})
    ls = pl.col("y").least_squares
    for expr in (
        ls.ols("x", pl.lit(1).alias("const"), mode="coefficients"),
        pl.struct("x", "y").least_squares.multi_target_ols("x"),
        ls.rls("x", mode="coefficients"),
        ls.rolling_ols("x", window_size=2, mode="coefficients"),
    ):
        query = df.lazy().select(expr)
        assert query.collect_schema() == query.collect().schema
    assert df.select(ls.ols("x", pl.lit(1).alias("const"), mode="coefficients")).item() == {
        "x": pytest.approx(1),
        "const": pytest.approx(2),
    }


@pytest.mark.parametrize("prior", [2.0, [2.0, -1.0]])
def test_recursive_prior_all_modes(prior):
    df = pl.DataFrame({"x": [1.0, 2.0, 3.0], "y": [4.0, 3.0, 2.0]})
    x = np.column_stack([df["x"], np.ones(len(df))])
    y = df["y"].to_numpy()
    expected = []
    for end in range(1, len(df) + 1):
        design = x[:end]
        expected.append(np.linalg.solve(design.T @ design + np.eye(2), design.T @ y[:end] + prior))
    fit = pl.col("y").least_squares.rls
    opts = {"initial_state_mean": prior, "initial_state_covariance": 1.0, "add_intercept": True}
    beta = df.select(fit("x", mode="coefficients", **opts)).unnest("coefficients")
    np.testing.assert_allclose(beta, expected, atol=1e-12)
    pred = (x * expected).sum(axis=1)
    np.testing.assert_allclose(df.select(fit("x", **opts)).to_series(), pred)
    np.testing.assert_allclose(df.select(fit("x", mode="residuals", **opts)).to_series(), y - pred)


@pytest.mark.parametrize("method", ["cd", "cd_active_set"])
def test_lasso_reactivates_features_and_ignores_zero_columns(method):
    df = pl.DataFrame(
        {"x": [1.0, -1.0, 1.0, -1.0], "z": [2.0, 0.0, 0.0, -2.0], "y": [1.0, 1.0, -1.0, -1.0]}
    )
    for features in (["x", "z"], ["zero", "x", "z"]):
        df = df.with_columns(zero=pl.lit(0.0))
        model = Lasso(alpha=0.1, fit_intercept=False, tol=1e-10).fit(df.select(features), df["y"])
        expr = pl.col("y").least_squares.lasso(
            *features, alpha=0.1, solve_method=method, mode="coefficients", tol=1e-10
        )
        np.testing.assert_allclose(df.select(expr).unnest("coefficients").row(0), model.coef_)


def test_positive_ridge_penalty_and_nnls():
    df = pl.DataFrame({"x": [1.0, 2.0, 3.0], "y": [1.0, 2.0, 3.0]})
    for alpha in [0.0, 2.0]:
        expected = Ridge(alpha=alpha, positive=True, fit_intercept=False).fit(
            df.select("x"), df["y"]
        )
        for fit in [pl.col("y").least_squares.ridge, pl.col("y").least_squares.ols]:
            beta = df.select(fit("x", alpha=alpha, positive=True, mode="coefficients")).item()
            assert beta["x"] == pytest.approx(expected.coef_[0])


@pytest.mark.parametrize("woodbury", [False, True])
def test_rolling_gaps_expire_before_warmup(woodbury):
    df = pl.DataFrame(
        {"x": [1.0] * 10, "y": [1.0, None, None, 4.0, 5.0, 6.0, None, None, 9.0, 10.0]}
    )
    expr = pl.col("y").least_squares.rolling_ols(
        "x",
        window_size=2,
        min_periods=2,
        mode="coefficients",
        null_policy="drop_window",
        use_woodbury=woodbury,
    )
    beta = df.select(expr).unnest("coefficients")["x"]
    np.testing.assert_allclose(beta, [np.nan] * 4 + [4.5, 5.5, 5.5, 5.5, 5.5, 9.5], equal_nan=True)
    assert df.with_columns(pl.lit(None, dtype=pl.Float64).alias("y")).select(expr).unnest(
        "coefficients"
    )["x"].null_count() == len(df)


@pytest.mark.parametrize("woodbury", [False, True])
def test_rolling_recovers_from_singular_window(woodbury):
    df = pl.DataFrame({"x": [1.0, 0.0, 0.0, 2.0, 4.0], "y": [1.0, 1.0, 1.0, 6.0, 4.0]})
    expr = pl.col("y").least_squares.rolling_ols(
        "x", window_size=2, min_periods=2, mode="coefficients", use_woodbury=woodbury
    )
    np.testing.assert_allclose(
        df.select(expr).unnest("coefficients")["x"], [np.nan, 1.0, 0.0, 3.0, 1.4]
    )


def test_zero_weight_rows_still_get_predictions():
    df = pl.DataFrame(
        {"x": [1.0, 2.0, 3.0, 4.0], "y": [2.0, 4.0, 99.0, 8.0], "w": [1.0, 1.0, 0.0, 1.0]}
    )
    ls = pl.col("y").least_squares
    for expr in [
        ls.wls("x", sample_weights="w"),
        ls.rolling_ols("x", window_size=3, sample_weights="w"),
    ]:
        np.testing.assert_allclose(df.select(expr).to_series(), [2.0, 4.0, 6.0, 8.0])
    multi = pl.struct("x", "y").least_squares.multi_target_ols("x", sample_weights="w")
    np.testing.assert_allclose(
        df.select(multi.alias("fit")).unnest("fit")["y"], [2.0, 4.0, 6.0, 8.0]
    )
    rls = df.select(ls.rls("x", sample_weights="w", initial_state_covariance=1.0)).to_series()
    assert rls[2] == pytest.approx(3 * 10 / 6)


@pytest.mark.parametrize("method", [None, "qr", "chol", "lu", "svd"])
def test_ols_singular_design(method):
    df = pl.DataFrame({"x": [1.0, 2.0, 3.0, 4.0], "y": [2.0, 4.0, 6.0, 8.0]})
    for extra in [pl.col("x"), pl.lit(0.0)]:
        features = df.with_columns(extra.alias("other"))
        expected = np.linalg.lstsq(
            features.select("x", "other").to_numpy(), df["y"].to_numpy(), rcond=None
        )[0]
        beta = features.select(
            pl.col("y").least_squares.ols("x", "other", mode="coefficients", solve_method=method)
        )
        np.testing.assert_allclose(beta.unnest("coefficients").row(0), expected, atol=1e-12)


@pytest.mark.parametrize("weight", [-1.0, np.inf, np.nan])
@pytest.mark.parametrize("mode", ["predictions", "coefficients", "statistics"])
def test_invalid_sample_weight(weight, mode):
    df = pl.DataFrame({"x": [1.0, 2.0], "y": [1.0, 2.0], "w": [1.0, weight]})
    with pytest.raises(pl.exceptions.ComputeError, match="sample weights"):
        df.select(pl.col("y").least_squares.wls("x", sample_weights="w", mode=mode))


def test_invalid_parameters_fail_before_solving():
    with pytest.raises(ValueError, match="min_periods"):
        pls.RollingKwargs(window_size=3, min_periods=4)
    with pytest.raises(ValueError, match="window_size"):
        pls.RollingKwargs(window_size=0)
    with pytest.raises(ValueError, match="half_life"):
        pls.RLSKwargs(half_life=0)
    with pytest.raises(ValueError, match="solve_method"):
        pls.OLSKwargs(alpha=1, solve_method="qr")
    df = pl.DataFrame({"x": [1.0, 2.0], "y": [1.0, 2.0]})
    with pytest.raises(pl.exceptions.ComputeError, match="initial_state_mean"):
        df.select(pl.col("y").least_squares.rls("x", initial_state_mean=[1.0, 2.0]))


@pytest.mark.parametrize("policy", ["drop_zero", "drop_y_zero_x"])
def test_extrapolation_on_missing_target(policy):
    df = pl.DataFrame({"x": [1.0, 2.0, 3.0], "y": [2.0, None, 6.0]})
    ls = pl.col("y").least_squares
    for fit in [ls.rolling_ols, ls.rls]:
        kwargs = {"window_size": 2} if fit == ls.rolling_ols else {}
        predictions = df.select(fit("x", null_policy=policy, **kwargs)).to_series()
        assert predictions[1] == pytest.approx(2 * predictions[0])


@pytest.mark.parametrize("null_policy", ["zero", "drop", "ignore"])
def test_predict_preserves_null_rolling_coefficients(null_policy):
    df = pl.DataFrame({"x": [1.0, 2.0, 3.0, 4.0], "y": [4.0, 6.0, 8.0, 10.0]})
    fit = pl.col("y").least_squares.rolling_ols
    options = {"window_size": 3, "min_periods": 3, "add_intercept": True}
    result = df.with_columns(fit("x", mode="coefficients", **options)).select(
        direct=fit("x", **options),
        predicted=pl.col("coefficients").least_squares.predict(
            "x", add_intercept=True, null_policy=null_policy
        ),
    )
    assert result["predicted"].to_list()[:2] == [None, None]
    assert result["predicted"].mean() == pytest.approx(result["direct"].mean())
    np.testing.assert_allclose(result["predicted"], result["direct"])


def test_predict_distinguishes_missing_coefficients_from_features_and_nan():
    df = pl.DataFrame(
        {"x": [1.0, None, 3.0], "slope": [None, 2.0, float("nan")], "const": [1.0] * 3}
    )
    coefficients = pl.struct(pl.col("slope").alias("x"), "const")
    predicted = df.select(coefficients.least_squares.predict("x", add_intercept=True)).to_series()
    assert predicted[0] is None
    assert predicted[1] == 1.0
    assert np.isnan(predicted[2])
