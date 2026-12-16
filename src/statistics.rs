use crate::least_squares::{svd_factors, CenteredRidge};
use faer_ext::{IntoFaer, IntoNdarray};
use ndarray::{Array1, Array2};
use statrs::distribution::{ContinuousCDF, StudentsT};

pub struct ResidualMetrics {
    pub mse: f64,
    pub mae: f64,
    pub r2: f64,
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
) -> ResidualMetrics {
    // with targets = sqrt(w) * y: sum(w * (y - mean_w)^2) = sum((targets - sqrt(w) * mean_w)^2),
    // where mean_w = sum(w * y) / sum(w) = sum(sqrt(w) * targets) / sum(sqrt(w)^2)
    let mean = match sqrt_weights {
        Some(sqrt_w) => sqrt_w.dot(targets) / sqrt_w.dot(sqrt_w),
        None => targets.mean().unwrap_or(0.0),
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

    ResidualMetrics { mse, mae, r2 }
}

/// Struct to hold standard errors and t-values for regression coefficients.
pub struct FeatureMetrics {
    pub standard_errors: Array1<f64>,
    pub t_values: Array1<f64>,
    pub p_values: Array1<f64>,
}

impl FeatureMetrics {
    fn undefined(p: usize) -> Self {
        Self {
            standard_errors: Array1::from_elem(p, f64::NAN),
            t_values: Array1::from_elem(p, f64::NAN),
            p_values: Array1::from_elem(p, f64::NAN),
        }
    }
}

/// Use the same thin SVD for the minimum-norm fit and covariance. An explicit
/// solver may supply the fit when the design is identifiable.
pub fn fit_statistics(
    x: &Array2<f64>,
    y: &Array1<f64>,
    alpha: f64,
    rcond: Option<f64>,
    sqrt_weights: Option<&Array1<f64>>,
    free_intercept: bool,
    explicit_fit: Option<impl FnOnce() -> Array1<f64>>,
) -> (Array1<f64>, ResidualMetrics, FeatureMetrics) {
    let (n, p) = x.dim();
    if x.is_empty() || !x.iter().chain(y).all(|v| v.is_finite()) {
        return (
            Array1::from_elem(p, f64::NAN),
            ResidualMetrics {
                mse: f64::NAN,
                mae: f64::NAN,
                r2: f64::NAN,
            },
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
    let metrics = compute_residual_metrics(y, &x.dot(&coefficients), sqrt_weights);
    if singular || !metrics.r2.is_finite() || df <= 0.0 || !df.is_finite() {
        return (coefficients, metrics, FeatureMetrics::undefined(p));
    }
    let variance = metrics.mse * n as f64 / df;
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
    let t_values =
        (&coefficients / &standard_errors).mapv(|t| if t.is_finite() { t } else { f64::NAN });
    let Ok(dist) = StudentsT::new(0.0, 1.0, df) else {
        return (coefficients, metrics, FeatureMetrics::undefined(p));
    };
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
        },
    )
}
