#![allow(clippy::unit_arg, clippy::unused_unit)]

use ndarray::{s, Array1, Array2, Axis};
use polars::prelude::*;
use pyo3_polars::derive::polars_expr;
use serde::Deserialize;
use std::borrow::Cow;
use std::str::FromStr;

use crate::least_squares::{
    solve_elastic_net, solve_multi_target, solve_ols, solve_recursive_least_squares, solve_ridge,
    solve_rolling_ols, CenteredRidge, NullPolicy, SolveMethod,
};
use crate::statistics::{fit_statistics, CovType, StatisticsOptions};

/// Validate weights before scaling any targets or features, including coefficients-only fits.
#[polars_expr(output_type=Float64)]
fn weight_scales(inputs: &[Series]) -> PolarsResult<Series> {
    let weights = inputs[0].f64()?;
    polars_ensure!(
        weights.into_no_null_iter().all(|w| w.is_finite() && w >= 0.0),
        ComputeError: "sample weights must be finite and non-negative"
    );
    Ok(weights.apply_values(f64::sqrt).into_series())
}

/// Polars can pass scalar expressions (including literals) as one-row series.
fn broadcast_inputs(inputs: &[Series]) -> PolarsResult<Cow<'_, [Series]>> {
    polars_ensure!(inputs.len() >= 2, ComputeError: "at least one feature is required");
    let n = inputs
        .iter()
        .map(|s| s.len())
        .find(|&len| len != 1)
        .unwrap_or(1);
    if inputs.iter().all(|s| s.len() == n) {
        return Ok(Cow::Borrowed(inputs));
    }
    polars_ensure!(inputs.iter().all(|s| s.len() == 1 || s.len() == n), ShapeMismatch: "inconsistent regression input lengths");
    Ok(Cow::Owned(
        inputs
            .iter()
            .map(|s| {
                if s.len() == n {
                    s.clone()
                } else {
                    s.new_from_index(0, n)
                }
            })
            .collect(),
    ))
}

/// Targets are already scaled in Python. Scale features only for fitting,
/// since dividing predictions by sqrt(weight) fails at zero weight.
fn prediction_inputs(
    inputs: &[Series],
    weighted: bool,
) -> PolarsResult<(Cow<'_, [Series]>, &[Series])> {
    if !weighted {
        return Ok((Cow::Borrowed(inputs), &inputs[1..]));
    }
    polars_ensure!(inputs.len() >= 3, ComputeError: "at least one feature is required");
    let weights = &inputs[inputs.len() - 1];
    let features = &inputs[1..inputs.len() - 1];
    let mut fit = Vec::with_capacity(inputs.len() - 1);
    fit.push(inputs[0].clone());
    for feature in features {
        fit.push((feature * weights)?);
    }
    Ok((Cow::Owned(fit), features))
}

/// convert a slice of polars series into a 2D feature array.
fn construct_features_array(inputs: &[Series], fill_zero: bool) -> Array2<f64> {
    let mut x = Array2::zeros((inputs[0].len(), inputs.len()));
    let missing = if fill_zero { 0.0 } else { f64::NAN };
    for (input, mut column) in inputs.iter().zip(x.columns_mut()) {
        let values = input
            .cast(&DataType::Float64)
            .expect("expected numeric features");
        let values = values.f64().unwrap();
        assert_eq!(values.len(), column.len());
        for (out, value) in column.iter_mut().zip(values.iter()) {
            *out = value.unwrap_or(missing);
        }
    }
    x
}

/// Convert a slice of polars series into target & feature ndarray objects.
pub fn convert_polars_to_ndarray(
    inputs: &[Series],
    null_policy: &NullPolicy,
    is_valid: Option<&BooleanChunked>,
) -> (Array1<f64>, Array2<f64>) {
    let m = inputs.len();
    assert!(m > 1, "must pass at least 2 series");

    // handle nulls according to the specified null policy
    let mut filtered_inputs = Vec::new();
    handle_nulls(inputs, null_policy, is_valid, &mut filtered_inputs);

    // prepare targets & features ndarrays. assume first series is targets and rest are features.
    let y = filtered_inputs[0]
        .cast(&DataType::Float64)
        .expect("Failed to cast targets series to f64");

    let y = Array1::from_iter(y.f64().unwrap().iter().map(|v| v.unwrap_or(f64::NAN)));

    // note that this was faster than converting polars series -> polars dataframe -> to_ndarray
    // assume first series is targets and rest are features.
    let x = construct_features_array(&filtered_inputs[1..], false);
    assert_eq!(
        x.len_of(Axis(0)),
        y.len(),
        "all input series passed must be of equal length"
    );

    (y, x)
}

fn float_fields(fields: &[Field]) -> Vec<Field> {
    fields
        .iter()
        .map(|f| Field::new(f.name.clone(), DataType::Float64))
        .collect()
}

fn coefficients_struct_dtype(input_fields: &[Field]) -> PolarsResult<Field> {
    // the first input field denotes the target, which we need not carry in output struct
    Ok(Field::new(
        "coefficients".into(),
        DataType::Struct(float_fields(&input_fields[1..])),
    ))
}

fn window_residuals_dtype(_input_fields: &[Field]) -> PolarsResult<Field> {
    Ok(Field::new(
        "window_residuals".into(),
        DataType::List(Box::new(DataType::Float64)),
    ))
}

/// Convert the coefficients into a Polars series of struct dtype.
fn convert_array_to_struct_series(
    array: &Array2<f64>,
    feature_names: &[&str],
    name: Option<&str>,
) -> Series {
    let fields: Vec<_> = array
        .columns()
        .into_iter()
        .enumerate()
        .map(|(i, col)| {
            let name = if feature_names[i].is_empty() {
                i.to_string()
            } else {
                feature_names[i].to_owned()
            };
            let values: Float64Chunked = col.iter().map(|&x| (!x.is_nan()).then_some(x)).collect();
            values.into_series().with_name(name.into())
        })
        .collect();
    StructChunked::from_series(
        name.unwrap_or("coefficients").into(),
        array.nrows(),
        fields.iter(),
    )
    .unwrap()
    .into_series()
}

fn mask_predictions(predictions: Vec<f64>, is_valid_mask: &BooleanChunked) -> Vec<Option<f64>> {
    is_valid_mask
        .iter()
        .zip(&predictions)
        // apply validity mask to predictions
        .map(|(valid, &prediction)| {
            if valid.unwrap_or(false) {
                Some(prediction)
            } else {
                None
            }
        })
        .collect()
}

enum Coefficients {
    Array1(Array1<f64>),
    Array2(Array2<f64>),
}

/// Computes linear predictions and returns a Polars series.
///
/// # Arguments
/// * `features` - A 2D array representing the features.
/// * `coefficients` - A 1D array representing the coefficients.
/// * `is_valid_mask` - An optional BooleanChunked series representing the validity mask.
/// * `name` - A string specifying the name of the resulting series.
///
/// # Returns
/// A Polars Series containing the computed predictions.
fn make_predictions(
    features: &Array2<f64>,
    coefficients: &Coefficients,
    is_valid_mask: Option<&BooleanChunked>,
    name: &str,
) -> Series {
    // compute dot product of (zero-filled) features with coefficients
    let predictions = match coefficients {
        Coefficients::Array1(coefficients) => features.dot(coefficients).to_vec(),
        Coefficients::Array2(coefficients) => (features * coefficients).sum_axis(Axis(1)).to_vec(),
    };

    if let Some(is_valid) = is_valid_mask {
        // is_valid mask has been passed: when true retain values and otherwise mask with None.
        let masked_predictions: Vec<Option<f64>> = mask_predictions(predictions, is_valid);
        Series::new(name.into(), &masked_predictions)
    } else {
        // no mask is provided, return predictions as-is
        Series::from_vec(name.into(), predictions)
    }
}

fn compute_is_valid_mask(
    inputs: &[Series],
    null_policy: &NullPolicy,
    multi_target_index: Option<usize>,
) -> Option<BooleanChunked> {
    let multi_target_index = multi_target_index.unwrap_or(0);
    match null_policy {
        // Compute the intersection of all non-null rows across input series
        NullPolicy::Drop | NullPolicy::DropZero | NullPolicy::DropWindow => {
            let is_valid_mask = inputs[0].is_not_null();
            Some(
                inputs[1..]
                    .iter()
                    .fold(is_valid_mask, |acc, s| acc & s.is_not_null()),
            )
        }
        // Compute non-null mask based on the first input series (i.e. targets)
        NullPolicy::DropYZeroX => match multi_target_index {
            0 => Some(inputs[0].is_not_null()),
            _ => Some(
                inputs[1..multi_target_index]
                    .iter()
                    .fold(inputs[0].is_not_null(), |acc, s| acc & s.is_not_null()),
            ),
        },
        _ => None,
    }
}

fn convert_is_valid_mask_to_vec(is_valid: &Option<BooleanChunked>, n_samples: usize) -> Vec<bool> {
    if let Some(boolean_chunked) = is_valid {
        assert_eq!(
            boolean_chunked.len(),
            n_samples,
            "length of is_valid mask must match number of samples"
        );
        boolean_chunked
            .iter()
            .map(|opt_bool| opt_bool.unwrap_or(false))
            .collect()
    } else {
        vec![true; n_samples]
    }
}

/// Handles null values in the input series based on the specified null policy.
///
/// # Arguments
///
/// * `inputs` - A slice of input series to be processed.
/// * `null_policy` - The null handling policy to be applied.
/// * `is_valid_mask` - A boolean array which specifies, based on the chosen null policy,
///   which row samples are valid.
/// * `outputs` - A mutable reference to a vector of series where null values have been handled
///   according to the specified policy. If no null handling is required
///   (NullPolicy::Ignore), `outputs` will contain a reference to the original `inputs`
fn handle_nulls(
    inputs: &[Series],
    null_policy: &NullPolicy,
    is_valid_mask: Option<&BooleanChunked>,
    outputs: &mut Vec<Series>,
) {
    match null_policy {
        NullPolicy::Zero => {
            // Zero out any nulls across all input series
            outputs.extend(
                inputs
                    .iter()
                    .map(|s| s.fill_null(FillNullStrategy::Zero).unwrap()),
            );
        }
        NullPolicy::DropYZeroX => {
            // Compute non-null mask based on the first input series (i.e. targets)
            let is_valid_mask = is_valid_mask.unwrap();
            // Apply mask to all series, then additionally fill any remaining nulls with zero
            outputs.extend(inputs.iter().map(|s| {
                s.filter(is_valid_mask)
                    .expect("Failed to filter input series with targets not-null mask!")
                    .fill_null(FillNullStrategy::Zero)
                    .unwrap()
            }));
        }
        NullPolicy::Drop | NullPolicy::DropZero | NullPolicy::DropWindow => {
            // Compute the intersection of all non-null rows across input series
            let is_valid_mask = is_valid_mask.unwrap();
            // Apply mask to all input series
            outputs.extend(inputs.iter().map(|s| {
                s.filter(is_valid_mask)
                    .expect("Failed to filter input series with common not-null mask!")
            }));
        }
        // For `Ignore`, simply assign inputs to outputs
        // this approach of working with references should avoid copying unnecessarily
        NullPolicy::Ignore => outputs.extend_from_slice(inputs),
    }
}

#[derive(Deserialize)]
pub struct OLSKwargs {
    #[serde(default)]
    cov_type: CovType,
    confidence_level: f64,
    alpha: Option<f64>,
    #[serde(default)]
    free_intercept: bool,
    l1_ratio: Option<f64>,
    max_iter: Option<usize>,
    tol: Option<f64>,
    positive: Option<bool>,
    solve_method: Option<String>,
    null_policy: Option<String>,
    rcond: Option<f64>,
    // For weighted statistics and predictions the last input is sqrt(weight).
    has_sample_weights: Option<bool>,
}

#[derive(Deserialize)]
pub struct RLSKwargs {
    has_sample_weights: Option<bool>,
    half_life: Option<f64>,
    initial_state_covariance: Option<f64>,
    initial_state_mean: Option<Vec<f64>>,
    initial_state_scalar: Option<f64>,
    null_policy: Option<String>,
}

impl RLSKwargs {
    fn prior(&self, width: usize) -> PolarsResult<Option<Array1<f64>>> {
        if let Some(values) = &self.initial_state_mean {
            polars_ensure!(values.len() == width, ComputeError: "initial_state_mean must contain one value per coefficient");
            Ok(Some(Array1::from(values.clone())))
        } else {
            Ok(self
                .initial_state_scalar
                .map(|v| Array1::from_elem(width, v)))
        }
    }
}

#[derive(Deserialize)]
pub struct RollingKwargs {
    has_sample_weights: Option<bool>,
    window_size: usize,
    min_periods: Option<usize>,
    use_woodbury: Option<bool>,
    alpha: Option<f64>,
    #[serde(default)]
    free_intercept: bool,
    null_policy: Option<String>,
}

#[derive(Deserialize)]
pub struct PredictKwargs {
    null_policy: Option<String>,
}

pub trait HasNullPolicy {
    fn get_null_policy(&self) -> NullPolicy;
}

macro_rules! impl_has_null_policy {
    ($($struct:ident),*) => {
        $(
            impl HasNullPolicy for $struct {
                fn get_null_policy(&self) -> NullPolicy {
                    self.null_policy.as_ref().map(|s| NullPolicy::from_str(s.as_str())
                    .expect("Invalid null_policy detected!")).unwrap_or(NullPolicy::Ignore)
                }
            }
        )*
    };
}

impl_has_null_policy!(OLSKwargs, RLSKwargs, RollingKwargs, PredictKwargs);

fn _get_least_squares_coefficients(
    targets: &Array1<f64>,
    features: &Array2<f64>,
    kwargs: OLSKwargs,
) -> Array1<f64> {
    // handle degenerate case of no data
    if features.is_empty() {
        return Array1::zeros(features.len_of(Axis(1)));
    }

    let alpha = kwargs.alpha.unwrap_or(0.0);
    let positive = kwargs.positive.unwrap_or(false);
    let solve_method = kwargs
        .solve_method
        .map(|s| SolveMethod::from_str(s.as_str()).expect("invalid solve_method detected!"));
    if alpha == 0.
        && !positive
        && matches!(
            solve_method,
            None | Some(SolveMethod::SVD) | Some(SolveMethod::QR)
        )
    {
        solve_ols(targets, features, solve_method, kwargs.rcond)
    } else if alpha >= 0. && kwargs.l1_ratio.unwrap_or(0.0) == 0. && !positive {
        if alpha > 0.0 && kwargs.free_intercept {
            let design = CenteredRidge::new(features);
            let (y, mean) = design.center(targets.view());
            let mut beta = solve_ridge(&y, &design.x, alpha, solve_method, kwargs.rcond);
            design.restore(beta.view_mut(), mean);
            beta
        } else {
            solve_ridge(targets, features, alpha, solve_method, kwargs.rcond)
        }
    } else {
        solve_elastic_net(
            targets,
            features,
            alpha,
            kwargs.l1_ratio,
            kwargs.max_iter,
            kwargs.tol,
            kwargs.positive,
            solve_method,
        )
    }
}

#[polars_expr(output_type=Float64)]
fn least_squares(inputs: &[Series], kwargs: OLSKwargs) -> PolarsResult<Series> {
    let inputs = &*broadcast_inputs(inputs)?;
    let weighted = kwargs.has_sample_weights.unwrap_or(false);
    let (fit, raw_features) = prediction_inputs(inputs, weighted)?;
    let inputs = &*fit;
    let null_policy = kwargs.get_null_policy();
    let is_valid = compute_is_valid_mask(inputs, &null_policy, None);
    let (y_fit, x_fit) = convert_polars_to_ndarray(inputs, &null_policy, is_valid.as_ref());
    let coefficients =
        Coefficients::Array1(_get_least_squares_coefficients(&y_fit, &x_fit, kwargs));

    if !weighted && matches!(null_policy, NullPolicy::Ignore | NullPolicy::Zero) {
        // absent additional filtering: features for fitting is the same as for prediction
        Ok(make_predictions(
            &x_fit,
            &coefficients,
            is_valid.as_ref(),
            inputs[0].name(),
        ))
    } else {
        // ensure that predictions broadcast to the same shape as original inputs (don't drop rows)
        let x_predict = construct_features_array(raw_features, null_policy != NullPolicy::Ignore);
        if null_policy == NullPolicy::Drop {
            // if null policy is drop: mask invalid rows with is_valid BooleanChunked
            Ok(make_predictions(
                &x_predict,
                &coefficients,
                is_valid.as_ref(),
                inputs[0].name(),
            ))
        } else {
            // Otherwise always produce valid predictions as dot product of zero-filled features w/
            // estimated coefficients.
            Ok(make_predictions(
                &x_predict,
                &coefficients,
                None,
                inputs[0].name(),
            ))
        }
    }
}

#[polars_expr(output_type_func=coefficients_struct_dtype)]
fn least_squares_coefficients(inputs: &[Series], kwargs: OLSKwargs) -> PolarsResult<Series> {
    let inputs = &*broadcast_inputs(inputs)?;
    let null_policy = kwargs.get_null_policy();
    let is_valid = compute_is_valid_mask(inputs, &null_policy, None);
    let (y, x) = convert_polars_to_ndarray(inputs, &null_policy, is_valid.as_ref());
    // force into 1 x K 2-d array, so that we can return a series of struct
    let coefficients = _get_least_squares_coefficients(&y, &x, kwargs).insert_axis(Axis(0));
    // convert coefficients to a polars struct
    let feature_names: Vec<&str> = inputs[1..]
        .iter()
        .map(|input| input.name().as_str())
        .collect();
    assert_eq!(
        feature_names.len(),
        coefficients.len_of(Axis(1)),
        "number of coefficients must match number of features!"
    );
    let series = convert_array_to_struct_series(&coefficients, &feature_names, None);
    Ok(series.with_name("coefficients".into()))
}

fn statistics_struct_dtype(_input_fields: &[Field]) -> PolarsResult<Field> {
    // Define the fields for the statistics struct
    let fields = vec![
        Field::new("r2".into(), DataType::Float64),
        Field::new("mae".into(), DataType::Float64),
        Field::new("mse".into(), DataType::Float64),
        Field::new(
            "feature_names".into(),
            DataType::List(Box::new(DataType::String)),
        ),
        Field::new(
            "coefficients".into(),
            DataType::List(Box::new(DataType::Float64)),
        ),
        Field::new(
            "standard_errors".into(),
            DataType::List(Box::new(DataType::Float64)),
        ),
        Field::new(
            "t_values".into(),
            DataType::List(Box::new(DataType::Float64)),
        ),
        Field::new(
            "p_values".into(),
            DataType::List(Box::new(DataType::Float64)),
        ),
        Field::new("n_obs".into(), DataType::UInt64),
        Field::new("df_model".into(), DataType::Float64),
        Field::new("df_resid".into(), DataType::Float64),
        Field::new("adjusted_r2".into(), DataType::Float64),
        Field::new("f_statistic".into(), DataType::Float64),
        Field::new("f_p_value".into(), DataType::Float64),
        Field::new(
            "ci_lower".into(),
            DataType::List(Box::new(DataType::Float64)),
        ),
        Field::new(
            "ci_upper".into(),
            DataType::List(Box::new(DataType::Float64)),
        ),
    ];

    // Create a struct type field with the defined fields
    Ok(Field::new("statistics".into(), DataType::Struct(fields)))
}

#[polars_expr(output_type_func=statistics_struct_dtype)]
fn least_squares_statistics(inputs: &[Series], kwargs: OLSKwargs) -> PolarsResult<Series> {
    let inputs = &*broadcast_inputs(inputs)?;
    let null_policy = kwargs.get_null_policy();
    let is_valid = compute_is_valid_mask(inputs, &null_policy, None);
    let (y_fit, x) = convert_polars_to_ndarray(inputs, &null_policy, is_valid.as_ref());

    // for weighted regressions the last input holds sqrt(sample weights), which is never null
    // (so null handling is unaffected); split it off from the features.
    let has_sample_weights = kwargs.has_sample_weights.unwrap_or(false);
    let n_features = inputs.len() - 1 - usize::from(has_sample_weights);
    let (x_fit, sqrt_weights) = if has_sample_weights {
        let sqrt_weights = x.column(n_features).to_owned();
        (x.slice(s![.., ..n_features]).to_owned(), Some(sqrt_weights))
    } else {
        (x, None)
    };

    let lambda = kwargs.alpha.unwrap_or(0.0);
    polars_ensure!(
        lambda.is_finite() && lambda >= 0.0
            && !kwargs.positive.unwrap_or(false) && kwargs.l1_ratio.unwrap_or(0.0) == 0.0,
        ComputeError: "statistics require unconstrained OLS or Ridge with finite non-negative alpha"
    );
    polars_ensure!(lambda == 0.0 || kwargs.cov_type == CovType::Nonrobust, ComputeError: "Robust covariance requires OLS or WLS");
    let explicit = !matches!(kwargs.solve_method.as_deref(), None | Some("svd"));
    let (coefficients, residual_metrics, feature_metrics) = fit_statistics(
        &x_fit,
        &y_fit,
        StatisticsOptions {
            alpha: lambda,
            rcond: kwargs.rcond,
            free_intercept: kwargs.free_intercept,
            cov_type: kwargs.cov_type,
            confidence_level: kwargs.confidence_level,
        },
        sqrt_weights.as_ref(),
        explicit.then_some(|| _get_least_squares_coefficients(&y_fit, &x_fit, kwargs)),
    );

    let feature_names: Vec<&str> = inputs[1..=n_features]
        .iter()
        .map(|input| input.name().as_str())
        .collect();
    let feature_names = Series::from_iter(feature_names);

    // Each metric occupies one row in the output struct.
    let fields = [
        Series::new("r2".into(), &[residual_metrics.r2]),
        Series::new("mae".into(), &[residual_metrics.mae]),
        Series::new("mse".into(), &[residual_metrics.mse]),
        Series::new("feature_names".into(), [feature_names]),
        Series::new(
            "coefficients".into(),
            [coefficients.iter().collect::<Series>()],
        ),
        Series::new(
            "standard_errors".into(),
            [feature_metrics.standard_errors.iter().collect::<Series>()],
        ),
        Series::new(
            "t_values".into(),
            [feature_metrics.t_values.iter().collect::<Series>()],
        ),
        Series::new(
            "p_values".into(),
            [feature_metrics.p_values.iter().collect::<Series>()],
        ),
        Series::new("n_obs".into(), &[y_fit.len() as u64]),
        Series::new("df_model".into(), &[residual_metrics.df_model]),
        Series::new("df_resid".into(), &[residual_metrics.df_resid]),
        Series::new("adjusted_r2".into(), &[residual_metrics.adjusted_r2]),
        Series::new("f_statistic".into(), &[residual_metrics.f_statistic]),
        Series::new("f_p_value".into(), &[residual_metrics.f_p_value]),
        Series::new(
            "ci_lower".into(),
            [feature_metrics.ci_lower.iter().collect::<Series>()],
        ),
        Series::new(
            "ci_upper".into(),
            [feature_metrics.ci_upper.iter().collect::<Series>()],
        ),
    ];
    Ok(StructChunked::from_series("statistics".into(), 1, fields.iter())?.into_series())
}

fn multi_target_struct_dtype(input_fields: &[Field]) -> PolarsResult<Field> {
    let DataType::Struct(fields) = &input_fields[0].dtype else {
        polars_bail!(ComputeError: "multi-target regression requires a struct target")
    };
    Ok(Field::new(
        "predictions".into(),
        DataType::Struct(float_fields(fields)),
    ))
}

#[polars_expr(output_type_func=multi_target_struct_dtype)]
fn multi_target_least_squares(inputs: &[Series], kwargs: OLSKwargs) -> PolarsResult<Series> {
    let inputs = &*broadcast_inputs(inputs)?;
    let weighted = kwargs.has_sample_weights.unwrap_or(false);
    let (fit, raw_features) = prediction_inputs(inputs, weighted)?;
    let inputs = &*fit;
    let null_policy = kwargs.get_null_policy();

    // compute targets
    let targets_struct = inputs[0]
        .struct_()
        .expect("the first series in a multi-target regression must be a struct");
    let targets = targets_struct.fields_as_series();
    let target_series = targets.as_slice();

    // concatenate multi-target and feature series
    let series = [target_series, &inputs[1..]].concat();

    // define number of target series
    let m = target_series.len();

    // compute validity mask
    let is_valid = compute_is_valid_mask(&series, &null_policy, Some(m));

    // handle nulls according to the specified null policy (this should just work for multi-target)
    let mut filtered_series = Vec::new();
    handle_nulls(
        &series,
        &null_policy,
        is_valid.as_ref(),
        &mut filtered_series,
    );

    // compute filtered features & targets array
    let features_array = construct_features_array(&filtered_series[m..], true);
    let targets_array = construct_features_array(&filtered_series[..m], true);

    // this should be K x M, where K is number of features
    let coefficients = if kwargs.free_intercept
        && kwargs.alpha.unwrap_or_default() > 0.0
        && !features_array.is_empty()
    {
        let design = CenteredRidge::new(&features_array);
        let mut centered = targets_array;
        let mut means = Vec::with_capacity(m);
        for mut col in centered.columns_mut() {
            let (values, mean) = design.center(col.view());
            col.assign(&values);
            means.push(mean);
        }
        let mut beta = solve_multi_target(&centered, &design.x, kwargs.alpha, kwargs.rcond);
        for (col, mean) in beta.columns_mut().into_iter().zip(means) {
            design.restore(col, mean);
        }
        beta
    } else {
        solve_multi_target(&targets_array, &features_array, kwargs.alpha, kwargs.rcond)
    };
    assert_eq!(coefficients.nrows(), features_array.ncols());
    assert_eq!(coefficients.ncols(), m);

    let target_names: Vec<&str> = target_series.iter().map(|s| s.name().as_str()).collect();

    if !weighted && matches!(null_policy, NullPolicy::Ignore | NullPolicy::Zero) {
        let predictions = features_array.dot(&coefficients);
        Ok(convert_array_to_struct_series(
            &predictions,
            &target_names,
            Some("predictions"),
        ))
    } else {
        // compute unfiltered features array and predictions assuming zero filled features
        let features_array_predict =
            construct_features_array(raw_features, null_policy != NullPolicy::Ignore);
        let mut predictions = features_array_predict.dot(&coefficients);

        // re-mask invalid predictions
        if null_policy == NullPolicy::Drop {
            if let Some(is_valid) = is_valid {
                for (i, valid) in is_valid.iter().enumerate() {
                    if !valid.unwrap_or(false) {
                        predictions.slice_mut(s![i, ..]).fill(f64::NAN);
                    }
                }
            }
        }

        Ok(convert_array_to_struct_series(
            &predictions,
            &target_names,
            Some("predictions"),
        ))
    }
}

#[polars_expr(output_type_func=coefficients_struct_dtype)]
fn recursive_least_squares_coefficients(
    inputs: &[Series],
    kwargs: RLSKwargs,
) -> PolarsResult<Series> {
    let inputs = &*broadcast_inputs(inputs)?;
    let null_policy = kwargs.get_null_policy();

    let is_valid = compute_is_valid_mask(inputs, &null_policy, None);
    let is_valid = convert_is_valid_mask_to_vec(&is_valid, inputs[0].len());

    let (y, x) = convert_polars_to_ndarray(inputs, &NullPolicy::Zero, None);
    let coefficients = solve_recursive_least_squares(
        &y,
        &x,
        kwargs.half_life,
        kwargs.initial_state_covariance,
        kwargs.prior(x.ncols())?,
        &is_valid,
    );
    // convert coefficients to a polars struct
    let feature_names: Vec<&str> = inputs[1..]
        .iter()
        .map(|input| input.name().as_str())
        .collect();
    assert_eq!(
        feature_names.len(),
        coefficients.len_of(Axis(1)),
        "number of coefficients must match number of features!"
    );
    let series = convert_array_to_struct_series(&coefficients, &feature_names, None);
    Ok(series.with_name("coefficients".into()))
}

#[polars_expr(output_type=Float64)]
fn recursive_least_squares(inputs: &[Series], kwargs: RLSKwargs) -> PolarsResult<Series> {
    let inputs = &*broadcast_inputs(inputs)?;
    let weighted = kwargs.has_sample_weights.unwrap_or(false);
    let (fit, raw_features) = prediction_inputs(inputs, weighted)?;
    let inputs = &*fit;
    let null_policy = kwargs.get_null_policy();
    let is_valid = compute_is_valid_mask(inputs, &null_policy, None);
    let is_valid_vec = convert_is_valid_mask_to_vec(&is_valid, inputs[0].len());
    let (y, x) = convert_polars_to_ndarray(inputs, &NullPolicy::Zero, None);

    let coefficients = Coefficients::Array2(solve_recursive_least_squares(
        &y,
        &x,
        kwargs.half_life,
        kwargs.initial_state_covariance,
        kwargs.prior(x.ncols())?,
        &is_valid_vec,
    ));

    let raw = weighted.then(|| construct_features_array(raw_features, true));
    Ok(make_predictions(
        raw.as_ref().unwrap_or(&x),
        &coefficients,
        is_valid
            .as_ref()
            .filter(|_| matches!(null_policy, NullPolicy::Drop | NullPolicy::DropWindow)),
        inputs[0].name(),
    ))
}

#[polars_expr(output_type_func=coefficients_struct_dtype)]
fn rolling_least_squares_coefficients(
    inputs: &[Series],
    kwargs: RollingKwargs,
) -> PolarsResult<Series> {
    let inputs = &*broadcast_inputs(inputs)?;
    let null_policy = kwargs.get_null_policy();
    let is_valid = compute_is_valid_mask(inputs, &null_policy, None);
    let is_valid = convert_is_valid_mask_to_vec(&is_valid, inputs[0].len());
    let (y, x) = convert_polars_to_ndarray(inputs, &NullPolicy::Zero, None);
    let coefficients = solve_rolling_ols(
        &y,
        &x,
        kwargs.window_size,
        kwargs.min_periods,
        kwargs.use_woodbury,
        kwargs.alpha,
        kwargs.free_intercept,
        &is_valid,
        null_policy,
    );
    // convert coefficients to a polars struct
    let feature_names: Vec<&str> = inputs[1..]
        .iter()
        .map(|input| input.name().as_str())
        .collect();
    assert_eq!(
        feature_names.len(),
        coefficients.len_of(Axis(1)),
        "number of coefficients must match number of features!"
    );
    let series = convert_array_to_struct_series(&coefficients, &feature_names, None);
    Ok(series.with_name("coefficients".into()))
}

#[polars_expr(output_type=Float64)]
fn rolling_least_squares(inputs: &[Series], kwargs: RollingKwargs) -> PolarsResult<Series> {
    let inputs = &*broadcast_inputs(inputs)?;
    let weighted = kwargs.has_sample_weights.unwrap_or(false);
    let (fit, raw_features) = prediction_inputs(inputs, weighted)?;
    let inputs = &*fit;
    let null_policy = kwargs.get_null_policy();
    let is_valid = compute_is_valid_mask(inputs, &null_policy, None);
    let is_valid_vec = convert_is_valid_mask_to_vec(&is_valid, inputs[0].len());
    let (y, x) = convert_polars_to_ndarray(inputs, &NullPolicy::Zero, None);
    let coefficients = Coefficients::Array2(solve_rolling_ols(
        &y,
        &x,
        kwargs.window_size,
        kwargs.min_periods,
        kwargs.use_woodbury,
        kwargs.alpha,
        kwargs.free_intercept,
        &is_valid_vec,
        null_policy,
    ));

    let raw = weighted.then(|| construct_features_array(raw_features, true));
    Ok(make_predictions(
        raw.as_ref().unwrap_or(&x),
        &coefficients,
        is_valid
            .as_ref()
            .filter(|_| matches!(null_policy, NullPolicy::Drop | NullPolicy::DropWindow)),
        inputs[0].name(),
    ))
}

#[polars_expr(output_type_func=window_residuals_dtype)]
fn rolling_least_squares_window_residuals(
    inputs: &[Series],
    kwargs: RollingKwargs,
) -> PolarsResult<Series> {
    let inputs = &*broadcast_inputs(inputs)?;
    let null_policy = kwargs.get_null_policy();
    if !matches!(null_policy, NullPolicy::Ignore | NullPolicy::DropWindow) {
        return Err(polars_err!(
            InvalidOperation:
            "mode='window_residuals' currently supports only null_policy='ignore' \
             or null_policy='drop_window'"
        ));
    }

    let min_periods = kwargs.min_periods.unwrap_or(0);
    if min_periods != kwargs.window_size {
        return Err(polars_err!(
            InvalidOperation:
            "mode='window_residuals' currently requires min_periods to equal window_size"
        ));
    }

    if null_policy == NullPolicy::Ignore && inputs.iter().any(|s| s.null_count() > 0) {
        return Err(polars_err!(
            InvalidOperation:
            "mode='window_residuals' with null_policy='ignore' requires inputs with no nulls; \
             use null_policy='drop_window' to return null for incomplete windows"
        ));
    }

    let is_valid = if null_policy == NullPolicy::DropWindow {
        let is_valid_mask = compute_is_valid_mask(inputs, &null_policy, None);
        convert_is_valid_mask_to_vec(&is_valid_mask, inputs[0].len())
    } else {
        vec![true; inputs[0].len()]
    };
    let (y, x) = convert_polars_to_ndarray(inputs, &NullPolicy::Zero, None);
    let n = y.len();
    let window_size = kwargs.window_size;
    let coefficients = solve_rolling_ols(
        &y,
        &x,
        window_size,
        kwargs.min_periods,
        kwargs.use_woodbury,
        kwargs.alpha,
        kwargs.free_intercept,
        &is_valid,
        null_policy,
    );

    if n < window_size {
        return Ok(ListChunked::full_null_with_dtype(
            inputs[0].name().clone(),
            n,
            &DataType::Float64,
        )
        .into_series());
    }

    let mut residual_windows: Vec<Option<Series>> = Vec::with_capacity(n);
    let mut has_valid_window = false;
    for i in 0..n {
        if i + 1 < window_size {
            residual_windows.push(None);
            continue;
        }

        let beta = coefficients.row(i);
        if !beta.iter().all(|value| value.is_finite()) {
            residual_windows.push(None);
            continue;
        }

        let window_start = i + 1 - window_size;
        if !is_valid[window_start..i + 1].iter().all(|valid| *valid) {
            residual_windows.push(None);
            continue;
        }

        let x_window = x.slice(s![window_start..i + 1, ..]);
        let y_window = y.slice(s![window_start..i + 1]);
        let predictions = x_window.dot(&beta);
        let residuals = (&y_window - &predictions).to_vec();
        has_valid_window = true;
        residual_windows.push(Some(Series::from_vec("".into(), residuals)));
    }

    if !has_valid_window {
        return Ok(ListChunked::full_null_with_dtype(
            inputs[0].name().clone(),
            n,
            &DataType::Float64,
        )
        .into_series());
    }

    let series = residual_windows
        .into_iter()
        .collect::<ListChunked>()
        .into_series()
        .with_name(inputs[0].name().clone());
    Ok(series)
}

/// This function provides a convenience expression to multiply fitted coefficients with features,
/// which may be particularly useful in case predicting on test data
/// (otherwise use direct prediction functions).
#[polars_expr(output_type=Float64)]
fn predict(inputs: &[Series], kwargs: PredictKwargs) -> PolarsResult<Series> {
    let inputs = &*broadcast_inputs(inputs)?;
    let null_policy = kwargs.get_null_policy();
    // The first input is always assumed to be the coefficient struct, and the remaining
    // input series are assumed to be an equivalent number of features.
    let fields = inputs[0].struct_()?.fields_as_series();

    polars_ensure!(fields.len() == inputs.len()-1, ShapeMismatch: "number of coefficients must match number of features");

    // compute predictions assuming zero filled features
    let features = construct_features_array(&inputs[1..], null_policy != NullPolicy::Ignore);
    let coefficients: Array2<f64> = construct_features_array(&fields, false);
    let predictions = (&features * &coefficients).sum_axis(Axis(1)).to_vec();

    // A rolling fit can return a valid struct with null fields before min_periods.
    // The feature fill policy does not supply missing coefficients.
    let mut validity = (null_policy == NullPolicy::Drop)
        .then(|| compute_is_valid_mask(inputs, &null_policy, None).unwrap());
    for field in fields.iter().filter(|field| field.null_count() > 0) {
        let present = field.is_not_null();
        validity = Some(match validity {
            Some(mask) => mask & present,
            None => present,
        });
    }

    if let Some(is_valid) = validity {
        Ok(Series::new(
            inputs[0].name().clone(),
            mask_predictions(predictions, &is_valid),
        ))
    } else {
        // Otherwise, simply return predictions
        Ok(Series::from_vec(inputs[0].name().clone(), predictions))
    }
}
