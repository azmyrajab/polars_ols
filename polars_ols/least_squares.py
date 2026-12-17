from __future__ import annotations

import logging
from math import isfinite
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    Dict,
    List,
    Literal,
    Optional,
    Set,
    Union,
    get_args,
)

import polars as pl
from polars.plugins import register_plugin_function

from polars_ols.utils import build_expressions_from_patsy_formula, parse_into_expr

if TYPE_CHECKING:
    ExprOrStr = Union[pl.Expr, str]

logger = logging.getLogger(__name__)

__all__ = [
    # fitting and prediction functions
    "compute_least_squares",
    "compute_recursive_least_squares",
    "compute_rolling_least_squares",
    "compute_least_squares_from_formula",
    "compute_multi_target_least_squares",
    "predict",
    # model specific parameters
    "OLSKwargs",
    "RLSKwargs",
    "RollingKwargs",
    # types controlling general modelling behaviour
    "NullPolicy",
    "OutputMode",
    "RollingOutputMode",
    "SolveMethod",
    "CovType",
]

NullPolicy = Literal[
    "zero",  # simply zero fills nulls in both targets & features
    "drop",  # drops any rows with nulls in fitting and masks associated predictions with nulls
    "ignore",  # use this option if nulls are already handled upstream
    "drop_zero",  # drops any rows with nulls in fitting, but then computes predictions
    # with zero filled features. Use this to allow for extrapolation.
    "drop_y_zero_x",  # only drops rows with null targets and fill any null features with zero
    "drop_window",  # only relevant to rolling window regression: this causes any observations
    # with nulls to be omitted and only valid observations within the fixed window are used.
]
OutputMode = Literal["predictions", "residuals", "coefficients", "statistics"]
RollingOutputMode = Literal["predictions", "residuals", "coefficients", "window_residuals"]
CovType = Literal["nonrobust", "HC0", "HC1", "HC2", "HC3"]
SolveMethod = Literal["qr", "svd", "chol", "lu", "cd", "cd_active_set"]

_VALID_NULL_POLICIES: Set[NullPolicy] = set(get_args(NullPolicy))
_VALID_OUTPUT_MODES: Set[OutputMode] = set(get_args(OutputMode))
_VALID_ROLLING_OUTPUT_MODES: Set[RollingOutputMode] = set(get_args(RollingOutputMode))
_EPSILON: float = 1.0e-12


@dataclass
class Kwargs:
    null_policy: NullPolicy = "ignore"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def __post_init__(self):
        # rust code does validate all options, but prefer to fail, on some, early
        assert self.null_policy in _VALID_NULL_POLICIES, (
            f"'null_policy' must be one of {_VALID_NULL_POLICIES}. You passed: {self.null_policy}"
        )


@dataclass
class OLSKwargs(Kwargs):
    """Specifies parameters relevant for regularized linear models: LASSO / Ridge / ElasticNet.

    Attributes:
        alpha: Regularization strength. Defaults to 0.0.
        l1_ratio: Mixing parameter for ElasticNet regularization (0 for Ridge, 1 for LASSO).
            Defaults to None (equivalent to Ridge regression).
        max_iter: Maximum number of iterations. Defaults to 1000 iterations.
        tol: Tolerance for convergence criterion. Defaults to 1.e-5.
        positive: Whether to enforce non-negativity constraints on coefficients.
            Defaults to False (no constraint on coefficients).
        null_policy: Strategy for handling missing data. Defaults to "ignore".
        solve_method: Algorithm used for computing least squares solution.
            Defaults to None, where a recommended default method is chosen based on problem
            specifics.
        penalize_intercept: Apply the Ridge penalty to an automatically added intercept.
        confidence_level: Two-sided coefficient confidence level, default 0.95.
        cov_type: Covariance estimator for OLS/WLS statistics. Defaults to "nonrobust".
        rcond: Optional float specifying cut-off ratio for small singular values. Only relevant for
               "SVD" solve methods. Defaults to None, where it is chosen as per
                numpy lstsq convention.
    """

    alpha: Optional[float] = 0.0
    l1_ratio: Optional[float] = None
    max_iter: Optional[int] = 1_000
    tol: Optional[float] = 1.0e-5
    positive: Optional[bool] = False  # if True, imposes non-negativity constraint on coefficients
    solve_method: Optional[SolveMethod] = None
    rcond: Optional[float] = None
    penalize_intercept: bool = False
    cov_type: CovType = "nonrobust"
    confidence_level: float = 0.95

    def __post_init__(self):
        if self.alpha is not None and (not isfinite(self.alpha) or self.alpha < 0):
            raise ValueError("alpha must be finite and non-negative")
        if self.l1_ratio is not None and not 0 <= self.l1_ratio <= 1:
            raise ValueError("l1_ratio must be between 0 and 1")
        if self.solve_method is not None:
            if self.positive or (self.alpha and self.l1_ratio):
                supported = {"cd", "cd_active_set"}
            elif self.alpha:
                supported = {"svd", "chol", "lu"}
            else:
                supported = {"svd", "chol", "lu", "qr"}
            if self.solve_method not in supported:
                raise ValueError(f"solve_method must be one of {sorted(supported)} for this model")
        if not 0 < self.confidence_level < 1:
            raise ValueError("confidence_level must be strictly between 0 and 1")
        if self.cov_type not in get_args(CovType):
            raise ValueError(f"cov_type must be one of {get_args(CovType)}")
        if self.cov_type != "nonrobust" and (self.alpha or self.positive or self.l1_ratio):
            raise ValueError("Robust covariance requires unconstrained OLS or WLS")
        valid_ols_policies = _VALID_NULL_POLICIES - {"drop_window"}
        # 'drop_window' is specific to rolling window models.
        assert self.null_policy in valid_ols_policies, (
            f"'null_policy' must be one of {valid_ols_policies}. You passed: {self.null_policy}"
        )


@dataclass
class RLSKwargs(Kwargs):
    """Specifies parameters of Recursive Least Squares models.

    Attributes:
        half_life: Half-life parameter for exponential forgetting. Defaults to None, which is
                          equivalent to expanding window least-squares (no forgetting).
        initial_state_mean: Denotes a prior for the mean value of the coefficients.
                          It can be either a scalar or a list. Defaults to None (no prior).
        initial_state_covariance: Scalar which denotes a prior of the uncertainty (variance)
                          around `initial_state_mean`. It can be thought of as inversely
                          proportional to the strength of an L2 penalty in a ridge regression.
                          Defaults to 10, intended to be a weak 'diffuse' prior.
        null_policy: Strategy for handling missing data. Defaults to "drop".
    """

    half_life: Optional[float] = None
    initial_state_covariance: Optional[float] = 10.0
    initial_state_mean: Union[Optional[List[float], float]] = None
    null_policy: NullPolicy = "drop"

    def __post_init__(self):
        super().__post_init__()
        if self.half_life is not None and not self.half_life > 0:
            raise ValueError("half_life must be positive")
        if self.initial_state_covariance is not None and not self.initial_state_covariance >= 0:
            raise ValueError("initial_state_covariance must be non-negative")


@dataclass
class RollingKwargs(Kwargs):
    """Specifies parameters of Rolling OLS model.

    Attributes:
        window_size: The size of the rolling window.
        min_periods: The minimum number of observations required to produce estimates.
        use_woodbury: Whether to use Woodbury matrix identity for faster computation.
                      Defaults to True if num_features > 10.
        alpha: L2 Regularization strength. Default is 0.0.
        penalize_intercept: Apply the Ridge penalty to an automatically added intercept.
        null_policy: Strategy for handling missing data. Defaults to "drop_window".
    """

    window_size: int = 1_000_000  # defaults to expanding OLS
    min_periods: Optional[int] = None
    use_woodbury: Optional[bool] = None
    alpha: Optional[float] = None  # optional ridge alpha
    null_policy: NullPolicy = "drop_window"
    penalize_intercept: bool = False

    def __post_init__(self):
        super().__post_init__()
        if self.window_size <= 0:
            raise ValueError("window_size must be positive")
        if self.min_periods is not None and not 1 <= self.min_periods <= self.window_size:
            raise ValueError("min_periods must be between 1 and window_size")
        if self.alpha is not None and (not isfinite(self.alpha) or self.alpha < 0):
            raise ValueError("alpha must be finite and non-negative")


def _plugin_kwargs(options: Kwargs, added_intercept: bool) -> Dict[str, Any]:
    params = options.to_dict()
    if "penalize_intercept" in params:
        penalize = params.pop("penalize_intercept")
        params["free_intercept"] = added_intercept and not penalize
    if isinstance(params.get("initial_state_mean"), (int, float)):
        params["initial_state_scalar"] = float(params.pop("initial_state_mean"))
    return params


def _pre_process_data(
    target: ExprOrStr,
    *features: ExprOrStr,
    sample_weights: Optional[ExprOrStr],
    add_intercept: bool,
):
    """Pre-processes the input data by adding an intercept to features and applying sample weights,
    if specified.

    Args:
        target: The target expression.
        *features: Variable number of feature expressions.
        sample_weights: Optional expression representing sample weights.
        add_intercept: Whether to add an intercept column.

    Returns:
        Processed target, features, weight scales, and whether an intercept was appended.
    """
    target = parse_into_expr(target)
    features = [parse_into_expr(f) for f in features]
    added_intercept = add_intercept and not any(
        f.meta.output_name(raise_if_undetermined=False) == "const" for f in features
    )
    if added_intercept:
        features.append(pl.repeat(1.0, pl.len()).alias("const"))
    # handle sample weights
    sqrt_w: Optional[pl.Expr] = None
    if sample_weights is not None:
        # missing sample weights are assumed to be minimal 'epsilon' weight
        weights = parse_into_expr(sample_weights).cast(pl.Float64).fill_null(_EPSILON**2)
        sqrt_w = register_plugin_function(
            plugin_path=Path(__file__).parent,
            function_name="weight_scales",
            args=[weights],
            is_elementwise=True,
        )
        target *= sqrt_w
    return target, features, sqrt_w, added_intercept


def _register_least_squares_plugin(
    target: ExprOrStr,
    *features: ExprOrStr,
    mode: Union[OutputMode, RollingOutputMode],
    function_name: str,
    ols_kwargs: Kwargs,
    returns_scalar_coefficients: bool = False,
    **kwargs,
):
    # pre-process features and targets prior to fitting
    if (
        isinstance(ols_kwargs, OLSKwargs)
        and (ols_kwargs.cov_type != "nonrobust" or ols_kwargs.confidence_level != 0.95)
        and mode != "statistics"
    ):
        raise ValueError("Covariance and confidence options require mode='statistics'")
    target = parse_into_expr(target)
    target_fit, features_fit, sqrt_w, added = _pre_process_data(target, *features, **kwargs)
    plugin_kwargs = _plugin_kwargs(ols_kwargs, added)

    # register either coefficient or prediction plugin functions
    if mode in {"coefficients", "statistics"}:
        if sqrt_w is not None:
            features_fit = [expr * sqrt_w for expr in features_fit]
        args = [target_fit, *features_fit]
        if mode == "statistics" and sqrt_w is not None:
            # r2 needs sqrt(sample weights) to compute the weighted total sum of squares;
            # broadcast it to the length of the target (sample weights may be a scalar)
            args.append(target.fill_null(0.0).mul(0.0).add(sqrt_w))
            plugin_kwargs["has_sample_weights"] = True
        return register_plugin_function(
            plugin_path=Path(__file__).parent,
            function_name=f"{function_name}_{mode}",
            args=args,
            kwargs=plugin_kwargs,
            is_elementwise=False,
            changes_length=returns_scalar_coefficients,
            returns_scalar=returns_scalar_coefficients,
            input_wildcard_expansion=True,
            pass_name_to_apply=True,
        ).alias(mode)
    else:
        # Keep original features for prediction, including rows with zero weight.
        args = [target_fit, *features_fit]
        if sqrt_w is not None:
            args.append(sqrt_w)
            plugin_kwargs["has_sample_weights"] = True
        predictions = register_plugin_function(
            plugin_path=Path(__file__).parent,
            function_name=function_name,
            args=args,
            kwargs=plugin_kwargs,
            is_elementwise=False,
            input_wildcard_expansion=True,
        )
        if mode == "predictions":
            return predictions
        else:
            return target - predictions


def compute_least_squares(
    target: ExprOrStr,
    *features: ExprOrStr,
    sample_weights: Optional[ExprOrStr] = None,
    add_intercept: bool = False,
    mode: OutputMode = "predictions",
    ols_kwargs: Optional[OLSKwargs] = None,
) -> pl.Expr:
    """Performs least squares regression.

    Depending on parameters provided this method supports a combination of sample weighting (WLS),
     L1/L2 regularization,
     and/or non-negativity constraint on coefficients.

    Args:
        target: The target expression.
        *features: Variable number of feature expressions.
        sample_weights: Optional expression representing sample weights.
        add_intercept: Whether to add an intercept column.
        mode: Mode of operation ("predictions", "residuals", "coefficients").
        ols_kwargs: Additional keyword arguments specific for regularized OLS models. See OLSKwargs.
    Returns:
        Resulting expression based on the chosen mode.
    """
    assert mode in _VALID_OUTPUT_MODES, f"'mode' must be one of {_VALID_OUTPUT_MODES}"
    ols_kwargs: OLSKwargs = ols_kwargs or OLSKwargs()

    # register either coefficient or prediction plugin functions
    return _register_least_squares_plugin(
        target,
        *features,
        mode=mode,
        function_name="least_squares",
        ols_kwargs=ols_kwargs,
        sample_weights=sample_weights,
        add_intercept=add_intercept,
        returns_scalar_coefficients=True,
    )


def compute_multi_target_least_squares(
    targets: ExprOrStr,
    *features: ExprOrStr,
    sample_weights: Optional[ExprOrStr] = None,
    add_intercept: bool = False,
    mode: OutputMode = "predictions",
    ols_kwargs: Optional[OLSKwargs] = None,
) -> pl.Expr:
    """Performs multi-target least squares regression.

    This function expects 'targets' to be of type struct with field names corresponding
    to each target series name. It returns an expression yielding a struct with similar field names
    and either predictions or residuals as values depending on the chosen mode.

    This is more efficient, but equivalent to, running 'N' multiple linear regressions of each
    underlying target onto the same set of features.

    OLS, WLS, & Ridge for both "prediction" and "residuals" modes are currently supported.
    For other configurations (e.g. LASSO): consider running multiple independent regressions on
    a multi-expression "target" using 'compute_least_squares'.
    """
    ols_kwargs = ols_kwargs or OLSKwargs()
    multi_target_conditions = not ols_kwargs.positive and (
        ols_kwargs.l1_ratio is None or ols_kwargs.l1_ratio == 0.0
    )
    msg = "Consider running multiple independent regressions on a multi-expression target!"
    assert multi_target_conditions, (
        "Multi-target regression is only supported for unconstrained OLS & Ridge problems." + msg
    )
    assert ols_kwargs.solve_method in {
        "svd",
        None,
    }, "only solve_method='svd' is supported for multi-target regressions"
    if mode not in {"predictions", "residuals"}:
        raise NotImplementedError(
            "Only mode={'predictions', 'residuals'} is currently supported. " + msg
        )

    return _register_least_squares_plugin(
        targets,
        *features,
        function_name="multi_target_least_squares",
        ols_kwargs=ols_kwargs,
        sample_weights=sample_weights,
        add_intercept=add_intercept,
        returns_scalar_coefficients=True,
        mode=mode,
    )


def compute_recursive_least_squares(
    target: ExprOrStr,
    *features: ExprOrStr,
    sample_weights: Optional[ExprOrStr] = None,
    add_intercept: bool = False,
    mode: OutputMode = "predictions",
    rls_kwargs: Optional[RLSKwargs] = None,
) -> pl.Expr:
    """Performs an efficient recursive least squares regression (RLS).

    Defaults to RLS with forgetting factor of 1.0 and a high initial state variance: equivalent to
     efficient 'streaming' expanding window OLS.

    Args:
        target: The target expression.
        *features: Variable number of feature expressions.
        sample_weights: Optional expression representing sample weights.
        add_intercept: Whether to add an intercept column.
        mode: Mode of operation ("predictions", "residuals", "coefficients").
        rls_kwargs: Additional keyword arguments for the recursive least squares model.
                    See RLSKwargs.

    Returns:
        Resulting expression based on the chosen mode.
    """
    valid_output_modes = _VALID_OUTPUT_MODES - {"statistics"}
    assert mode in valid_output_modes, f"'mode' must be one of {valid_output_modes}"
    rls_kwargs: RLSKwargs = rls_kwargs or RLSKwargs()
    # register either coefficient or prediction plugin functions
    return _register_least_squares_plugin(
        target,
        *features,
        mode=mode,
        function_name="recursive_least_squares",
        ols_kwargs=rls_kwargs,
        sample_weights=sample_weights,
        add_intercept=add_intercept,
    )


def compute_rolling_least_squares(
    target: ExprOrStr,
    *features: ExprOrStr,
    sample_weights: Optional[ExprOrStr] = None,
    add_intercept: bool = False,
    mode: RollingOutputMode = "predictions",
    rolling_kwargs: Optional[RollingKwargs] = None,
) -> pl.Expr:
    """Performs least squares regression in a rolling window fashion.

    Args:
        target: The target expression.
        *features: Variable number of feature expressions.
        sample_weights: Optional expression representing sample weights.
        add_intercept: Whether to add an intercept column.
        mode: Mode of operation ("predictions", "residuals", "coefficients",
              "window_residuals").
        rolling_kwargs: Additional keyword arguments for the rolling least squares model.
                        See RollingKwargs.

    Returns:
        Resulting expression based on the chosen mode.
    """
    valid_output_modes = _VALID_ROLLING_OUTPUT_MODES
    assert mode in valid_output_modes, f"'mode' must be one of {valid_output_modes}"
    rolling_kwargs: RollingKwargs = rolling_kwargs or RollingKwargs()

    if mode == "window_residuals":
        if sample_weights is not None:
            raise NotImplementedError(
                "mode='window_residuals' currently supports only sample_weights=None."
            )
        if rolling_kwargs.null_policy not in {"ignore", "drop_window"}:
            raise NotImplementedError(
                "mode='window_residuals' currently supports only null_policy='ignore' "
                "or null_policy='drop_window'."
            )
        if rolling_kwargs.min_periods != rolling_kwargs.window_size:
            raise NotImplementedError(
                "mode='window_residuals' currently requires min_periods to equal window_size."
            )
        target_fit, features_fit, _, added = _pre_process_data(
            target,
            *features,
            sample_weights=None,
            add_intercept=add_intercept,
        )
        return register_plugin_function(
            plugin_path=Path(__file__).parent,
            function_name="rolling_least_squares_window_residuals",
            args=[target_fit, *features_fit],
            kwargs=_plugin_kwargs(rolling_kwargs, added),
            is_elementwise=False,
            input_wildcard_expansion=True,
        )

    # register either coefficient or prediction plugin functions
    expr = _register_least_squares_plugin(
        target,
        *features,
        mode=mode,
        function_name="rolling_least_squares",
        ols_kwargs=rolling_kwargs,
        sample_weights=sample_weights,
        add_intercept=add_intercept,
    )
    if mode in {"predictions", "residuals"}:
        expr = expr.fill_nan(None)
    return expr


def compute_least_squares_from_formula(
    formula: str,
    sample_weights: Optional[ExprOrStr] = None,
    mode: OutputMode = "predictions",
    **kwargs,
) -> pl.Expr:
    """Performs least squares regression using a formula.

    Depending on choice of additional kwargs dispatches either rolling, recursive,
    on static least squares compute functions.

    Args:
        formula: Patsy-style formula string.
        sample_weights: Optional expression representing sample weights.
        mode: Mode of operation ("predictions", "residuals", "coefficients").
        **kwargs: Additional keyword arguments for the least squares function.

    Returns:
        Resulting expression based on the formula.
    """
    expressions, add_intercept = build_expressions_from_patsy_formula(
        formula, include_dependent_variable=True
    )
    # resolve additional kwargs and relevant ols compute function
    if (
        "half_life" in kwargs
        or "initial_state_mean" in kwargs
        or "initial_state_covariance" in kwargs
    ):
        rls_kwargs: RLSKwargs = RLSKwargs(**kwargs)
        func = partial(compute_recursive_least_squares, rls_kwargs=rls_kwargs)
    elif "window_size" in kwargs:
        rolling_kwargs: RollingKwargs = RollingKwargs(**kwargs)
        func = partial(compute_rolling_least_squares, rolling_kwargs=rolling_kwargs)
    else:
        ols_kwargs: OLSKwargs = OLSKwargs(**kwargs)
        func = partial(compute_least_squares, ols_kwargs=ols_kwargs)

    return func(
        expressions[0],
        *expressions[1:],
        add_intercept=add_intercept,
        sample_weights=sample_weights,
        mode=mode,
    )


def predict(
    coefficients: ExprOrStr,
    *features: ExprOrStr,
    null_policy: NullPolicy = "zero",
    add_intercept: bool = False,
    name: Optional[str] = None,
) -> pl.Expr:
    """Helper which computes predictions as a product of (aligned) coefficients with features.

    Args:
        coefficients: Polars expression returning a coefficients struct.
        *features: variable number of feature expressions.
        null_policy: specifies how nulls in features are handled. Defaults to zero filling.
        add_intercept: boolean indicating if a constant should be added to features.
        name: optional str defining an alias for computed predictions expression.

    Returns:
        polars expression denoting computed predictions.
    """
    assert null_policy in _VALID_NULL_POLICIES, "'null_policy' must be one of {drop, ignore, zero}"

    coefficients: pl.Expr = parse_into_expr(coefficients)
    features: List[pl.Expr] = [parse_into_expr(f) for f in features]

    if add_intercept:
        if any(f.meta.output_name(raise_if_undetermined=False) == "const" for f in features):
            logger.warning("feature named 'const' already detected, assuming it is the intercept")
        else:
            features += (pl.repeat(1.0, pl.len()).alias("const"),)
    return register_plugin_function(
        plugin_path=Path(__file__).parent,
        function_name="predict",
        args=[coefficients, *features],
        kwargs={"null_policy": null_policy},
        is_elementwise=False,
        input_wildcard_expansion=True,
    ).alias(name or "predictions")
