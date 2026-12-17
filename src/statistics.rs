use crate::least_squares::{svd_factors, CenteredRidge};
use faer::prelude::SpSolver;
use faer::Side;
use faer_ext::{IntoFaer, IntoNdarray};
use ndarray::{Array1, Array2, ArrayView2, Axis};
use statrs::distribution::{ContinuousCDF, FisherSnedecor, StudentsT};

pub struct ResidualMetrics {
    total_ss: f64,
    pub mse: f64,
    pub mae: f64,
    pub r2: f64,
    pub df_model: f64,
    pub df_resid: f64,
    pub adjusted_r2: f64,
    pub f_statistic: f64,
    pub f_p_value: f64,
}

impl ResidualMetrics {
    fn undefined() -> Self {
        Self {
            total_ss: f64::NAN,
            mse: f64::NAN,
            mae: f64::NAN,
            r2: f64::NAN,
            df_model: f64::NAN,
            df_resid: f64::NAN,
            adjusted_r2: f64::NAN,
            f_statistic: f64::NAN,
            f_p_value: f64::NAN,
        }
    }
}

// A constant regressor is proportional to sqrt(weight) in a whitened design.
fn constant_column(x: &Array2<f64>, weights: Option<&Array1<f64>>) -> Option<usize> {
    let first = match weights {
        Some(w) => w.iter().position(|&v| v > 0.0)?,
        None => 0,
    };
    x.columns().into_iter().position(|col| {
        let value = col[first] / weights.map_or(1.0, |w| w[first]);
        value != 0.0
            && col.iter().enumerate().all(|(i, &a)| {
                let expected = value * weights.map_or(1.0, |w| w[i]);
                (a - expected).abs() <= 4.0 * f64::EPSILON * expected.abs()
            })
    })
}

/// Computes the Mean Squared Error (MSE), Mean Absolute Error (MAE), and
/// R-squared (R2) coefficient of determination between actual and predicted values.
///
/// For weighted least squares, `targets` and `predicted` are scaled by sqrt(sample weights) and
/// `sqrt_weights` must hold those scaling factors, so that R2 uses the weighted total sum of
/// squares of the unscaled targets around their weighted mean.
fn compute_residual_metrics(
    targets: &Array1<f64>,
    predicted: &Array1<f64>,
    sqrt_weights: Option<&Array1<f64>>,
    has_constant: bool,
) -> ResidualMetrics {
    // with targets = sqrt(w) * y: sum(w * (y - mean_w)^2) = sum((targets - sqrt(w) * mean_w)^2),
    // where mean_w = sum(w * y) / sum(w) = sum(sqrt(w) * targets) / sum(sqrt(w)^2)
    let mean = if !has_constant {
        0.0
    } else {
        match sqrt_weights {
            Some(sqrt_w) => sqrt_w.dot(targets) / sqrt_w.dot(sqrt_w),
            None => targets.mean().unwrap_or(0.0),
        }
    };
    // Compare against an observed value to avoid treating roundoff in the
    // mean of a constant group as genuine target variation.
    let mut reference = None;
    let mut constant = true;
    let mut sum_sq_error = 0.0;
    let mut sum_abs_error = 0.0;
    let mut sum_sq_total = 0.0;

    for i in 0..targets.len() {
        let actual = targets[i];
        let weight = sqrt_weights.map_or(1.0, |w| w[i]);
        if weight > 0.0 {
            let value = actual / weight;
            let first = *reference.get_or_insert(value);
            let tolerance = if sqrt_weights.is_some() {
                2.0 * f64::EPSILON * first.abs()
            } else {
                0.0
            };
            constant &= (value - first).abs() <= tolerance;
        }
        let pred = predicted[i];
        let error = actual - pred;
        let centre = sqrt_weights.map_or(mean, |sqrt_w| sqrt_w[i] * mean);
        sum_sq_error += error.powi(2);
        sum_abs_error += error.abs();
        sum_sq_total += (actual - centre).powi(2);
    }

    let mse = sum_sq_error / targets.len() as f64;
    let mae = sum_abs_error / targets.len() as f64;
    let r2 = if !constant && sum_sq_total > 0.0 {
        1.0 - sum_sq_error / sum_sq_total
    } else {
        f64::NAN
    };

    ResidualMetrics {
        total_ss: sum_sq_total,
        mse,
        mae,
        r2,
        ..ResidualMetrics::undefined()
    }
}

/// Struct to hold standard errors and t-values for regression coefficients.
pub struct FeatureMetrics {
    pub standard_errors: Array1<f64>,
    pub t_values: Array1<f64>,
    pub p_values: Array1<f64>,
    pub ci_lower: Array1<f64>,
    pub ci_upper: Array1<f64>,
}

impl FeatureMetrics {
    fn undefined(p: usize) -> Self {
        Self {
            standard_errors: Array1::from_elem(p, f64::NAN),
            t_values: Array1::from_elem(p, f64::NAN),
            p_values: Array1::from_elem(p, f64::NAN),
            ci_lower: Array1::from_elem(p, f64::NAN),
            ci_upper: Array1::from_elem(p, f64::NAN),
        }
    }
}

#[derive(Default, Clone, Copy, PartialEq, serde::Deserialize)]
pub enum CovType {
    #[default]
    #[serde(rename = "nonrobust")]
    Nonrobust,
    HC0,
    HC1,
    HC2,
    HC3,
}

pub struct StatisticsOptions {
    pub alpha: f64,
    pub rcond: Option<f64>,
    pub free_intercept: bool,
    pub cov_type: CovType,
    pub confidence_level: f64,
}

// Compute X+ diag(omega) (X+)'. In weighted
// regressions U and the residuals already incorporate sqrt(weight).
fn robust_covariance(
    u: ArrayView2<f64>,
    v: ArrayView2<f64>,
    d: &Array1<f64>,
    residuals: &Array1<f64>,
    cov_type: CovType,
) -> Option<Array2<f64>> {
    let (n, p) = u.dim();
    let mut influence = u.dot(&(&v * d).t());
    for ((row, &residual), mut vector) in u
        .rows()
        .into_iter()
        .zip(residuals)
        .zip(influence.rows_mut())
    {
        let adjustment = match cov_type {
            CovType::HC0 => 1.0,
            CovType::HC1 => n as f64 / (n - p) as f64,
            CovType::HC2 | CovType::HC3 => {
                // h_ii is the squared row norm of U for a full-rank design.
                let gap = 1.0 - row.dot(&row);
                if gap <= 16.0 * f64::EPSILON * p as f64 {
                    return None;
                }
                if cov_type == CovType::HC2 {
                    gap.recip()
                } else {
                    gap.powi(-2)
                }
            }
            CovType::Nonrobust => unreachable!(),
        };
        vector *= residual * adjustment.sqrt();
    }
    Some(influence.t().dot(&influence))
}

// Wald test of all non-constant coefficients jointly equal to zero.
fn robust_f(beta: &Array1<f64>, covariance: &Array2<f64>, constant: Option<usize>) -> f64 {
    let slopes: Vec<_> = (0..beta.len()).filter(|&j| Some(j) != constant).collect();
    if slopes.is_empty() {
        return f64::NAN;
    }
    let b = beta.select(Axis(0), &slopes);
    let cov = covariance.select(Axis(0), &slopes).select(Axis(1), &slopes);
    let Ok(chol) = cov.view().into_faer().cholesky(Side::Lower) else {
        return f64::NAN;
    };
    let solved = chol.solve(&b.view().insert_axis(Axis(1)).into_faer());
    b.dot(&solved.as_ref().into_ndarray().column(0)) / slopes.len() as f64
}

/// Use the same thin SVD for the minimum-norm fit and covariance. An explicit
/// solver may supply the fit when the design is identifiable.
pub fn fit_statistics(
    x: &Array2<f64>,
    y: &Array1<f64>,
    options: StatisticsOptions,
    sqrt_weights: Option<&Array1<f64>>,
    explicit_fit: Option<impl FnOnce() -> Array1<f64>>,
) -> (Array1<f64>, ResidualMetrics, FeatureMetrics) {
    let StatisticsOptions {
        alpha,
        rcond,
        free_intercept,
        cov_type,
        confidence_level,
    } = options;
    let (n, p) = x.dim();
    if x.is_empty() || !x.iter().chain(y).all(|v| v.is_finite()) {
        return (
            Array1::from_elem(p, f64::NAN),
            ResidualMetrics::undefined(),
            FeatureMetrics::undefined(p),
        );
    }

    let centered = (alpha > 0.0 && free_intercept).then(|| CenteredRidge::new(x));
    let design = centered.as_ref().map_or(x, |c| &c.x);
    let svd = design.view().into_faer().thin_svd();
    let s = svd.s_diagonal().as_2d().into_ndarray().column(0).to_owned();
    let v = svd.v().into_ndarray();
    let d = svd_factors(&s, n.max(p), alpha, rcond);
    let rank = d.iter().filter(|&&factor| factor != 0.0).count();
    let singular = alpha == 0.0 && rank < p;
    let coefficients = if let Some(fit) = explicit_fit.filter(|_| !singular) {
        fit()
    } else {
        let u = svd.u().into_ndarray();
        if let Some(c) = &centered {
            let (target, mean) = c.center(y.view());
            let mut beta = v.dot(&(&d * &u.t().dot(&target)));
            c.restore(beta.view_mut(), mean);
            beta
        } else {
            v.dot(&(&d * &u.t().dot(y)))
        }
    };

    // tr(H) = sum(s² / (s² + alpha)). Count retained directions exactly for OLS.
    let df = if alpha == 0.0 {
        (n - rank) as f64
    } else {
        (n - usize::from(centered.is_some())) as f64 - s.dot(&d)
    };
    let fitted = x.dot(&coefficients);
    let constant = constant_column(x, sqrt_weights);
    let offset = usize::from(constant.is_some());
    let mut metrics =
        compute_residual_metrics(y, &fitted, sqrt_weights, alpha > 0.0 || constant.is_some());
    metrics.df_resid = df;
    if alpha == 0.0 {
        metrics.df_model = rank.saturating_sub(offset) as f64;
        if df > 0.0 {
            metrics.adjusted_r2 = 1.0 - (1.0 - metrics.r2) * (n - offset) as f64 / df;
        }
    }
    if singular || !metrics.r2.is_finite() || df <= 0.0 || !df.is_finite() {
        return (coefficients, metrics, FeatureMetrics::undefined(p));
    }
    let standard_errors = if cov_type == CovType::Nonrobust {
        let rss = metrics.mse * n as f64;
        let variance = rss / df;
        if metrics.df_model > 0.0 && variance > 0.0 {
            // Avoid dividing by 1 - R², which can round to zero for close fits.
            metrics.f_statistic = (metrics.total_ss - rss).max(0.0) / metrics.df_model / variance;
        }
        // diag(V diag(d²) V') gives the Ridge sandwich covariance up to sigma².
        let mut standard_errors = v
            .mapv(|z| z * z)
            .dot(&d.mapv(|z| z * z))
            .mapv(|z| (variance * z).sqrt());
        if let Some(c) = &centered {
            // Var(intercept) = Var(weighted mean) + means' Cov(slopes) means.
            let projected = c.means.dot(&v) * &d;
            standard_errors[p - 1] =
                (variance * (c.weight_sum.recip() + projected.dot(&projected))).sqrt();
        }
        standard_errors
    } else {
        let Some(cov) = robust_covariance(svd.u().into_ndarray(), v, &d, &(y - &fitted), cov_type)
        else {
            return (coefficients, metrics, FeatureMetrics::undefined(p));
        };
        metrics.f_statistic = robust_f(&coefficients, &cov, constant);
        cov.diag().mapv(f64::sqrt)
    };
    if metrics.f_statistic.is_finite() && metrics.f_statistic >= 0.0 {
        if let Ok(f_dist) = FisherSnedecor::new(metrics.df_model, df) {
            metrics.f_p_value = f_dist.sf(metrics.f_statistic);
        }
    }
    let t_values =
        (&coefficients / &standard_errors).mapv(|t| if t.is_finite() { t } else { f64::NAN });
    let Ok(dist) = StudentsT::new(0.0, 1.0, df) else {
        return (coefficients, metrics, FeatureMetrics::undefined(p));
    };
    let critical = -dist.inverse_cdf((1.0 - confidence_level) / 2.0);
    let margin = &standard_errors * critical;
    let ci_lower = &coefficients - &margin;
    let ci_upper = &coefficients + &margin;
    let p_values = t_values.mapv(|t| {
        if t.is_finite() {
            2.0 * dist.sf(t.abs())
        } else {
            f64::NAN
        }
    });
    (
        coefficients,
        metrics,
        FeatureMetrics {
            standard_errors,
            t_values,
            p_values,
            ci_lower,
            ci_upper,
        },
    )
}
