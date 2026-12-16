use std::cmp::{max, min};
use std::collections::VecDeque;
use std::str::FromStr;

use faer::linalg::solvers::SolverCore;
use faer::prelude::*;
use faer::Side;
use faer_ext::{IntoFaer, IntoNdarray};

#[allow(unused_imports)]
use ndarray::{
    array, s, Array, Array1, Array2, ArrayBase, ArrayView1, Axis, Dim, Dimension, Ix2, NewAxis,
    OwnedRepr,
};

/// Invert square matrix input using either Cholesky or LU decomposition
pub fn inv(array: &Array2<f64>, use_cholesky: bool) -> Array2<f64> {
    let m = array.view().into_faer();
    if use_cholesky {
        match m.cholesky(Side::Lower) {
            Ok(cholesky) => {
                return cholesky.inverse().as_ref().into_ndarray().to_owned();
            }
            Err(_) => {
                #[cfg(debug_assertions)]
                println!("Cholesky decomposition failed, falling back to LU decomposition");
            }
        }
    }
    // fall back to LU decomposition
    m.partial_piv_lu()
        .inverse()
        .as_ref()
        .into_ndarray()
        .to_owned()
}

#[derive(Debug, PartialEq)]
pub enum SolveMethod {
    QR,
    SVD,
    Cholesky,
    LU,
    CD,          // coordinate-descent for elastic net problem
    CDActiveSet, // coordinate-descent w/ active set
}

impl FromStr for SolveMethod {
    type Err = ();

    fn from_str(input: &str) -> Result<SolveMethod, Self::Err> {
        match input {
            "qr" => Ok(SolveMethod::QR),
            "svd" => Ok(SolveMethod::SVD),
            "chol" => Ok(SolveMethod::Cholesky),
            "lu" => Ok(SolveMethod::LU),
            "cd" => Ok(SolveMethod::CD),
            "cd_active_set" => Ok(SolveMethod::CDActiveSet),
            _ => Err(()),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum NullPolicy {
    Zero,
    Drop,
    Ignore,
    DropZero,
    DropYZeroX,
    DropWindow,
}

impl FromStr for NullPolicy {
    type Err = ();

    fn from_str(input: &str) -> Result<NullPolicy, Self::Err> {
        match input {
            "zero" => Ok(NullPolicy::Zero),
            "drop" => Ok(NullPolicy::Drop),
            "drop_window" => Ok(NullPolicy::DropWindow),
            "ignore" => Ok(NullPolicy::Ignore),
            "drop_y_zero_x" => Ok(NullPolicy::DropYZeroX),
            "drop_zero" => Ok(NullPolicy::DropZero),
            _ => Err(()),
        }
    }
}

/// Project the weighted design off the final, automatically added intercept.
/// Its entries are sqrt(weight), or one for ordinary Ridge. Keep a zero
/// column as a placeholder so the coefficient layout stays unchanged.
pub(crate) struct CenteredRidge<'a> {
    pub x: Array2<f64>,
    pub means: Array1<f64>,
    pub weight_sum: f64,
    intercept: ArrayView1<'a, f64>,
}

impl<'a> CenteredRidge<'a> {
    pub fn new(x: &'a Array2<f64>) -> Self {
        let last = x.ncols() - 1;
        let intercept = x.column(last);
        let weight_sum = intercept.dot(&intercept);
        // With zero total weight there is no identifiable intercept. Keep
        // the design finite and mark the intercept undefined on restoration.
        let means = if weight_sum == 0.0 {
            Array1::zeros(x.ncols())
        } else {
            intercept.dot(x) / weight_sum
        };
        let mut centered = x.clone();
        for (mut column, mean) in centered.columns_mut().into_iter().zip(&means) {
            column.scaled_add(-mean, &intercept);
        }
        centered.column_mut(last).fill(0.0);
        Self {
            x: centered,
            means,
            weight_sum,
            intercept,
        }
    }

    pub fn center(&self, y: ArrayView1<f64>) -> (Array1<f64>, f64) {
        if self.weight_sum == 0.0 {
            return (y.to_owned(), f64::NAN);
        }
        let mean = self.intercept.dot(&y) / self.weight_sum;
        (&y - &(&self.intercept * mean), mean)
    }

    pub fn restore(&self, mut beta: ndarray::ArrayViewMut1<f64>, mean: f64) {
        let last = beta.len() - 1;
        beta[last] = 0.0;
        beta[last] = mean - self.means.dot(&beta);
    }
}

/// Diagonal of the regularized pseudoinverse in the singular vector basis.
pub(crate) fn svd_factors(
    s: &Array1<f64>,
    max_dim: usize,
    alpha: f64,
    rcond: Option<f64>,
) -> Array1<f64> {
    let max_value = s.iter().skip(1).copied().fold(s[0], f64::max);

    // set singular values less than or equal to ``rcond * largest_singular_value`` to zero.
    let cutoff = rcond.unwrap_or(f64::EPSILON * max_dim as f64) * max_value;
    s.mapv(|v| {
        if v <= cutoff || v == 0.0 {
            0.0
        } else if alpha == 0.0 {
            v.recip()
        } else {
            v / (v * v + alpha)
        }
    })
}

/// Solves ridge regression using Singular Value Decomposition (SVD).
///
/// # Arguments
///
/// * `y` - Target vector.
/// * `x` - Feature matrix.
/// * `alpha` - Ridge parameter.
/// * `rcond` - Relative condition number used to determine cutoff for small singular values.
///
/// # Returns
///
/// * Result of ridge regression as a 1-dimensional array.
#[inline]
fn solve_ridge_svd<I>(
    y: &ArrayBase<OwnedRepr<f64>, I>,
    x: &Array2<f64>,
    alpha: f64,
    rcond: Option<f64>,
) -> ArrayBase<OwnedRepr<f64>, I>
where
    I: Dimension,
{
    let x_faer = x.view().into_faer();

    let y_faer = if y.ndim() == 2 {
        y.view()
            .into_dimensionality::<Ix2>()
            .expect("could not reshape y")
            .into_faer()
    } else {
        y.view()
            .insert_axis(Axis(1))
            .into_dimensionality::<Ix2>()
            .expect("could not reshape y")
            .into_faer()
    };

    let is_multi_target = y.ndim() == 2;

    // compute SVD and extract u, s, vt
    let svd = x_faer.thin_svd();
    let u = svd.u();
    let v = svd.v().into_ndarray();
    let s = svd.s_diagonal();

    // convert s into ndarray
    let s: Array1<f64> = s.as_2d().into_ndarray().slice(s![.., 0]).into_owned();
    let d = svd_factors(&s, max(x.ncols(), x.nrows()), alpha, rcond);

    let binding = u.transpose() * y_faer;

    if is_multi_target {
        let u_t_y = binding.as_ref().into_ndarray().to_owned();
        let d_ut_y_t = &d * &u_t_y.t();
        v.dot(&d_ut_y_t.t())
            .to_owned()
            .into_dimensionality::<I>()
            .expect("could not reshape output")
    } else {
        let u_t_y: Array1<f64> = binding
            .as_ref()
            .into_ndarray()
            .slice(s![.., 0])
            .into_owned();
        let d_ut_y = &d * &u_t_y;
        v.dot(&d_ut_y)
            .into_dimensionality::<I>()
            .expect("could not reshape output")
    }
}

fn solve_ols_svd<D>(y: &Array<f64, D>, x: &Array2<f64>, rcond: Option<f64>) -> Array<f64, D>
where
    D: Dimension,
{
    solve_ridge_svd(y, x, 0.0, rcond)
}

/// Solves least-squares regression using QR decomposition w/ pivoting.
#[inline]
fn solve_ols_qr(y: &Array1<f64>, x: &Array2<f64>) -> Array1<f64> {
    // compute least squares solution via QR
    let x_faer = x.view().into_faer();
    let y_faer = y.slice(s![.., NewAxis]).into_faer();
    if x.nrows() < x.ncols() {
        return solve_ols_svd(y, x, None);
    }
    let qr = x_faer.col_piv_qr();
    let r = qr.compute_thin_r();
    let cutoff = f64::EPSILON * x.nrows() as f64 * r.read(0, 0).abs();
    if r.read(x.ncols() - 1, x.ncols() - 1).abs() <= cutoff {
        return solve_ols_svd(y, x, None);
    }
    let coefficients = qr.solve_lstsq(&y_faer);
    coefficients
        .as_ref()
        .into_ndarray()
        .slice(s![.., 0])
        .to_owned()
}

#[allow(clippy::too_long_first_doc_paragraph)]
/// Solves an ordinary least squares problem using QR or SVD
/// Inputs: features (2d ndarray), targets (1d ndarray), and an optional enum denoting solve method
/// Outputs: 1-d OLS coefficients
pub fn solve_ols(
    y: &Array1<f64>,
    x: &Array2<f64>,
    solve_method: Option<SolveMethod>,
    rcond: Option<f64>,
) -> Array1<f64> {
    let n_features = x.len_of(Axis(1));
    let n_samples = x.len_of(Axis(0));

    let solve_method = match solve_method {
        Some(SolveMethod::QR) => SolveMethod::QR,
        Some(SolveMethod::SVD) => SolveMethod::SVD,
        None => {
            // automatically determine recommended solution method based on shape of data
            if n_samples > n_features {
                SolveMethod::QR
            } else {
                SolveMethod::SVD
            }
        }
        _ => panic!("Only 'QR' and 'SVD' are currently supported solve methods for OLS."),
    };

    if solve_method == SolveMethod::QR {
        // compute least squares solution via QR
        solve_ols_qr(y, x)
    } else {
        solve_ols_svd(y, x, rcond)
    }
}

/// Solve multi-target least squares regression using SVD
pub fn solve_multi_target(
    y: &Array2<f64>,
    x: &Array2<f64>,
    alpha: Option<f64>,
    rcond: Option<f64>,
) -> Array2<f64> {
    // handle degenerate case of no data
    if x.is_empty() {
        return Array2::zeros((x.ncols(), y.ncols())); // n_features x n_targets
    }
    // Choose SVD implementation based on L2 regularization
    let alpha = alpha.unwrap_or(0.0);
    if alpha > 0.0 {
        solve_ridge_svd(y, x, alpha, rcond)
    } else {
        solve_ols_svd(y, x, rcond)
    }
}

/// Reject singular normal equations, including pivots that are only positive
/// because of roundoff. The caller can then choose the appropriate SVD fallback.
fn solve_normal_equations(
    gram: &Array2<f64>,
    rhs: &Array1<f64>,
    method: Option<SolveMethod>,
) -> Option<Array1<f64>> {
    let matrix = gram.view().into_faer();
    let rhs = rhs.slice(s![.., NewAxis]).into_faer();
    let eps = f64::EPSILON * gram.nrows() as f64;
    let solution = if method == Some(SolveMethod::LU) {
        let lu = matrix.partial_piv_lu();
        let upper = lu.compute_u();
        if (0..gram.nrows()).any(|i| upper.read(i, i).abs() <= eps * gram[(i, i)].abs()) {
            return None;
        }
        lu.solve(&rhs)
    } else {
        let chol = matrix.cholesky(Side::Lower).ok()?;
        let lower = chol.compute_l();
        if (0..gram.nrows()).any(|i| lower.read(i, i).powi(2) <= eps * gram[(i, i)].abs()) {
            return None;
        }
        chol.solve(&rhs)
    };
    let beta = solution.as_ref().into_ndarray().column(0).to_owned();
    beta.iter().all(|v| v.is_finite()).then_some(beta)
}

/// Solves a ridge regression problem of the form: ||y - x B|| + alpha * ||B||
/// Inputs: features (2d ndarray), targets (1d ndarray), ridge alpha scalar
#[inline]
pub fn solve_ridge(
    y: &Array1<f64>,
    x: &Array2<f64>,
    alpha: f64,
    solve_method: Option<SolveMethod>,
    rcond: Option<f64>,
) -> Array1<f64> {
    assert!(alpha >= 0., "alpha must be non-negative");
    match solve_method {
        Some(SolveMethod::Cholesky) | Some(SolveMethod::LU) | None => {
            let x_t = &x.t();
            let x_t_x = x_t.dot(x);
            let x_t_y = x_t.dot(y);
            let eye = Array::eye(x_t_x.shape()[0]);
            let ridge_matrix = &x_t_x + &eye * alpha;
            solve_normal_equations(&ridge_matrix, &x_t_y, solve_method)
                .unwrap_or_else(|| solve_ridge_svd(y, x, alpha, rcond))
        }
        Some(SolveMethod::SVD) => solve_ridge_svd(y, x, alpha, rcond),
        _ => panic!(
            "Only 'Cholesky', 'LU', & 'SVD' are currently supported solver \
        methods for Ridge."
        ),
    }
}

fn soft_threshold(x: &f64, alpha: f64, positive: bool) -> f64 {
    let mut result = x.signum() * (x.abs() - alpha).max(0.0);
    if positive {
        result = result.max(0.0);
    }
    result
}

/// Solves an elastic net regression problem of the form: 1 / (2 * n_samples) * ||y - Xw||_2
/// + alpha * l1_ratio * ||w||_1 + 0.5 * alpha * (1 - l1_ratio) * ||w||_2.
///   Uses cyclic coordinate descent with efficient 'naive updates' and a
///   general soft thresholding function.
#[allow(clippy::too_many_arguments)]
pub fn solve_elastic_net(
    y: &Array1<f64>,
    x: &Array2<f64>,
    alpha: f64,            // non-negative regularization parameter
    l1_ratio: Option<f64>, // scalar strictly between 0 (full ridge) and 1 (full lasso)
    max_iter: Option<usize>,
    tol: Option<f64>,       // controls convergence criteria between iterations
    positive: Option<bool>, // enforces non-negativity constraint
    solve_method: Option<SolveMethod>,
) -> Array1<f64> {
    let l1_ratio = l1_ratio.unwrap_or(0.0);
    let max_iter = max_iter.unwrap_or(1_000);
    let tol = tol.unwrap_or(0.00001);
    let positive = positive.unwrap_or(false);
    let solve_method = solve_method.unwrap_or(SolveMethod::CD);

    match solve_method {
        SolveMethod::CD | SolveMethod::CDActiveSet => {}
        _ => panic!(
            "Only solve_method 'CD' (coordinate descent) is currently supported \
        for Elastic Net / Lasso problems."
        ),
    }
    assert!(alpha >= 0., "alpha must be non-negative");
    assert!(
        (0.0..=1.).contains(&l1_ratio),
        "'l1_ratio' must be strictly between 0. and 1."
    );

    let (n_samples, n_features) = (x.shape()[0], x.shape()[1]);
    let mut w = Array1::<f64>::zeros(n_features);
    let mut residuals = y.to_owned();
    // The Ridge API uses unnormalized RSS, including positive Ridge.
    let alpha = if l1_ratio == 0.0 {
        alpha
    } else {
        alpha * n_samples as f64
    };
    let l1 = alpha * l1_ratio;
    let l2 = alpha * (1.0 - l1_ratio);
    let norms = x.map_axis(Axis(0), |col| col.dot(&col));
    let mut full_sweep = true;
    for _ in 0..max_iter {
        let mut change = 0.0;
        for j in 0..n_features {
            if norms[j] == 0.0 || (!full_sweep && w[j] == 0.0) {
                continue;
            }
            let column = x.column(j);
            let score = column.dot(&residuals) + norms[j] * w[j];
            let updated = soft_threshold(&score, l1, positive) / (norms[j] + l2);
            let delta = updated - w[j];
            if delta != 0.0 {
                residuals.scaled_add(-delta, &column);
                w[j] = updated;
                change += delta * delta;
            }
        }
        // Correlated features can become active after other coefficients move.
        // Verify convergence on all coordinates before terminating.
        let converged = change.sqrt() < tol;
        if full_sweep && converged {
            break;
        }
        full_sweep = solve_method == SolveMethod::CD || converged;
    }

    w
}

pub struct RecursiveLeastSquares {
    forgetting_factor: f64,
    // exponential decay factor
    coef: Array1<f64>,
    // coefficient vector
    p: Array2<f64>,
    // state covariance
    k: Array1<f64>, // kalman gain
}

impl RecursiveLeastSquares {
    pub fn new(
        num_features: usize,
        lam: f64,
        half_life: Option<f64>,
        initial_state_mean: Option<Array1<f64>>,
    ) -> Self {
        // calculate forgetting_factor based on the value of half_life, default to 1.0
        // (expanding ols)
        let forgetting_factor = if let Some(half_life) = half_life {
            (0.5f64.ln() / half_life).exp()
        } else {
            1.0
        };

        let coef = Array1::<f64>::zeros(num_features);
        let p = Array2::<f64>::eye(num_features) * lam;
        let k = Array1::<f64>::zeros(num_features);
        let coef = initial_state_mean.unwrap_or(coef);
        RecursiveLeastSquares {
            forgetting_factor,
            coef,
            p,
            k,
        }
    }

    pub fn update(&mut self, x: &Array1<f64>, y: f64) {
        let r = 1.0 + x.t().dot(&self.p).dot(x) / self.forgetting_factor;
        self.k
            .assign(&(&self.p.dot(x) / (r * self.forgetting_factor)));
        let residuals = y - x.dot(&self.coef);
        self.coef.assign(&(&self.coef + &(&self.k * residuals)));
        let k_ = &self.k.view().insert_axis(Axis(1)); // K x 1
        self.p
            .assign(&(&self.p / self.forgetting_factor - k_.dot(&k_.t()) * r));
    }

    #[allow(dead_code)]
    pub fn predict(&self, x: &Array1<f64>) -> f64 {
        x.dot(&self.coef)
    }
}

/// Solves an online least squares problem updating coefficients with every sample.
///
/// This function performs online least squares regression, updating the coefficients
/// with every sample. It uses the Recursive Least Squares (RLS) algorithm to adaptively
/// update the coefficients as new data arrives.
///
/// # Arguments
/// * `y` - A reference to a one-dimensional array containing the target values.
/// * `x` - A reference to a two-dimensional array containing the input features.
/// * `half_life` - An optional parameter representing the half-life of forgetting past information
///   in the Recursive Least Squares algorithm. A smaller half-life places more
///   weight on recent samples.
/// * `initial_state_covariance` - An optional parameter representing the initial covariance
///   matrix of the state estimation. Default value is 10.0.
/// * `initial_state_mean` - An optional parameter representing the initial mean vector of the
///   state estimation. If not provided, it is initialized to zeros.
/// * `is_valid` - A slice of booleans indicating if each sample is valid.
///
/// # Returns
/// A two-dimensional array containing the updated coefficients of the linear regression model.
pub fn solve_recursive_least_squares(
    y: &Array1<f64>,
    x: &Array2<f64>,
    half_life: Option<f64>,
    initial_state_covariance: Option<f64>,
    initial_state_mean: Option<Array1<f64>>,
    is_valid: &[bool],
) -> Array2<f64> {
    let (n_samples, n_features) = (x.shape()[0], x.shape()[1]);
    let mut recursive_least_squares = RecursiveLeastSquares::new(
        n_features,
        initial_state_covariance.unwrap_or(10.0),
        half_life,
        initial_state_mean,
    );
    // let mut predictions = Array1::<f64>::zeros(n_samples);
    let mut coefficients = Array2::<f64>::zeros((n_samples, n_features));

    for t in 0..n_samples {
        let y_t = y[t];
        let x_t = x.slice(s![t, ..]).to_owned();
        if is_valid[t] {
            recursive_least_squares.update(&x_t, y_t);
        }
        coefficients
            .slice_mut(s![t, ..])
            .assign(&recursive_least_squares.coef.view());
        // predictions[t] = recursive_least_squares.predict(&x_t);
    }
    coefficients
}

pub fn outer_product(u: &ArrayView1<f64>, v: &ArrayView1<f64>) -> Array2<f64> {
    // Reshape u and v to have a shape of (n, 1) and (1, m) respectively
    let u_reshaped = u.insert_axis(Axis(1));
    let v_reshaped = v.insert_axis(Axis(0));

    // Compute the outer product using broadcasting and dot product
    u_reshaped.dot(&v_reshaped)
}

fn inv_diag(c: &Array2<f64>) -> Array2<f64> {
    let s = c.raw_dim();
    assert_eq!(s[0], s[1]);
    let mut res: Array2<f64> = Array2::zeros(s);
    for i in 0..s[0] {
        res[(i, i)] = c[(i, i)].recip();
    }
    res
}

/// Computes the Woodbury update of a matrix A_inv using matrices U, V, B_inv.
///
/// The Woodbury update is a method to efficiently update the inverse of a matrix A_inv
/// when adding or removing rows or columns from the original matrix.
///
/// The Woodbury update formula is given by:
///
/// ```text
/// (A + U C V)^{-1} = A^{-1} - A^{-1} U (C^{-1} + V A^{-1} U)^{-1} V A^{-1}
/// ```
pub fn woodbury_update(
    a_inv: &Array2<f64>,
    u: &Array2<f64>,
    c: &Array2<f64>,
    v: &Array2<f64>,
    c_is_diag: Option<bool>,
) -> Array2<f64> {
    // Check if c_is_diag is Some(true)
    let inv_c = if let Some(true) = c_is_diag {
        inv_diag(c)
    } else {
        inv(c, false)
    }; // r x r
       // compute V inv(A)
    let v_inv_a = v.dot(a_inv); // r x K
    let inv_a_u = a_inv.dot(u); // K x r
                                // compute term (C^{-1} + V A^{-1} U)^{-1}
    let intermediate = inv(&(inv_c + v.dot(&inv_a_u)), false); // r x r
    a_inv - inv_a_u.dot(&intermediate).dot(&v_inv_a) // K x K
}

/// Function to update inv(X^TX) by x_update array of rank r using Woodbury Identity.
pub fn update_xtx_inv(
    xtx_inv: &Array2<f64>,
    x_update: &Array2<f64>,
    c: Option<&Array2<f64>>,
) -> Array2<f64> {
    // Reshape x_new and x_old for Woodbury update
    let u = x_update.t().to_owned(); // K x r
    let v = u.t().to_owned(); // r x K

    // let c = Array2::eye(u.shape()[1]); // Identity matrix r x r
    let default = Array2::eye(u.shape()[1]);
    let c = c.unwrap_or(&default);

    // Apply Woodbury update
    woodbury_update(xtx_inv, &u, c, &v, Some(true))
}

/// Trait representing rolling OLS state updates.
trait RollingOLSUpdate {
    /// creates a new state
    fn new(xtx: Array2<f64>, xty: Array1<f64>) -> Self;

    /// Updates the state with a new observations.
    fn update<'a>(
        &mut self,
        x_new: ArrayView1<'a, f64>,
        y_new: f64,
        x_prev: Option<ArrayView1<'a, f64>>,
        y_prev: Option<f64>,
    );

    /// subtracts previous observations without adding new ones
    fn subtract(&mut self, x_prev: ArrayView1<f64>, y_prev: f64);

    /// Solves the regression equation and returns the coefficients.
    fn solve(&mut self) -> Array1<f64>;
}

struct NonWoodburyState {
    xtx: Array2<f64>,
    xty: Array1<f64>,
}

struct WoodburyState {
    xtx_inv: Array2<f64>,
    xty: Array1<f64>,
    c: Array2<f64>,
}

impl RollingOLSUpdate for NonWoodburyState {
    /// Creates a new RollingOLSState instance.
    fn new(xtx: Array2<f64>, xty: Array1<f64>) -> Self {
        NonWoodburyState { xtx, xty }
    }

    /// Updates the state with a new observation.
    fn update<'a>(
        &mut self,
        x_new: ArrayView1<'a, f64>,
        y_new: f64,
        x_prev: Option<ArrayView1<'a, f64>>,
        y_prev: Option<f64>,
    ) {
        self.xtx += &outer_product(&x_new, &x_new);
        self.xty = &self.xty + &x_new * y_new;

        if let Some(x_prev) = x_prev {
            let y_prev = y_prev.expect(
                "either both or neither of \
                                             x_prev & y_prev must be valid at the same time",
            );
            self.xtx -= &outer_product(&x_prev, &x_prev);
            self.xty = &self.xty - &x_prev * y_prev;
        }
    }

    fn subtract(&mut self, x_prev: ArrayView1<f64>, y_prev: f64) {
        self.xtx -= &outer_product(&x_prev, &x_prev);
        self.xty = &self.xty - &x_prev * y_prev;
    }

    fn solve(&mut self) -> Array1<f64> {
        solve_normal_equations(&self.xtx, &self.xty, None)
            .unwrap_or_else(|| solve_ols_svd(&self.xty, &self.xtx, None))
    }
}

impl RollingOLSUpdate for WoodburyState {
    /// Creates a new WoodburyState instance.
    fn new(xtx: Array2<f64>, xty: Array1<f64>) -> Self {
        WoodburyState {
            xtx_inv: xtx,
            xty,
            // make array 'c': [[-1, 0], [0, 1]]; which drops old and adds new
            c: array![[-1., 0.], [0., 1.]],
        }
    }

    /// Updates the state with a new observation.
    fn update<'a>(
        &mut self,
        x_new: ArrayView1<'a, f64>,
        y_new: f64,
        x_prev: Option<ArrayView1<'a, f64>>,
        y_prev: Option<f64>,
    ) {
        if let Some(x_prev) = x_prev {
            let y_prev = y_prev.expect(
                "either both or neither of \
                                             x_prev & y_prev must be valid at the same time",
            );
            // create rank 2 update array
            let mut x_update = ndarray::stack(Axis(0), &[x_prev, x_new]).unwrap(); // 2 x K

            // multiply x_old row by -1.0 (subtract the previous contribution)
            x_update.row_mut(0).mapv_inplace(|elem| -elem);

            // update inv(XTX) and XTY
            self.xtx_inv = update_xtx_inv(&self.xtx_inv, &x_update, Some(&self.c));
            self.xty = &self.xty + &x_new * y_new   // add new contribution
                - &x_prev * y_prev; // subtract old contribution
        } else {
            let x_update = x_new.insert_axis(Axis(0)).into_owned(); // 1 x K
            self.xtx_inv = update_xtx_inv(&self.xtx_inv, &x_update, None);
            self.xty = &self.xty + &x_new * y_new;
        }
    }

    fn subtract(&mut self, x_prev: ArrayView1<f64>, y_prev: f64) {
        self.xty = &self.xty - &x_prev * y_prev;
        let x_update = x_prev.insert_axis(Axis(0)).into_owned(); // 1 x K
        self.xtx_inv = update_xtx_inv(&self.xtx_inv, &x_update, Some(&array![[-1.0]]));
    }

    fn solve(&mut self) -> Array1<f64> {
        self.xtx_inv.dot(&self.xty)
    }
}

/// Enum representing different variants of RollingOLSState.
enum RollingOLSState {
    NonWoodbury(NonWoodburyState),
    Woodbury(WoodburyState),
}

impl RollingOLSState {
    /// Updates the state with a new observation.
    fn update<'a>(
        &mut self,
        x_new: ArrayView1<'a, f64>,
        y_new: f64,
        x_prev: Option<ArrayView1<'a, f64>>,
        y_prev: Option<f64>,
    ) {
        match self {
            RollingOLSState::NonWoodbury(state) => state.update(x_new, y_new, x_prev, y_prev),
            RollingOLSState::Woodbury(state) => state.update(x_new, y_new, x_prev, y_prev),
        }
    }

    fn subtract(&mut self, x_prev: ArrayView1<f64>, y_prev: f64) {
        match self {
            RollingOLSState::NonWoodbury(state) => state.subtract(x_prev, y_prev),
            RollingOLSState::Woodbury(state) => state.subtract(x_prev, y_prev),
        }
    }

    /// Solves the regression equation and returns the coefficients.
    fn solve(&mut self) -> Array1<f64> {
        match self {
            RollingOLSState::NonWoodbury(state) => state.solve(),
            RollingOLSState::Woodbury(state) => state.solve(),
        }
    }
}

/// Solves rolling ordinary least squares (OLS) regression.
///
/// This function calculates the coefficients of the linear regression model
/// using rolling windows. It takes a dependent variable `y`, an independent variable matrix `x`,
/// the size of the rolling window, the minimum number of periods required to calculate
/// coefficients, and an optional flag to specify whether to use Woodbury matrix identity
/// for additional efficiency in case of large number of features.
///
/// # Arguments
///
/// * `y` - A reference to a 1-dimensional array representing the dependent variable.
/// * `x` - A reference to a 2-dimensional array representing the independent variables.
/// * `window_size` - The size of the rolling window.
/// * `min_periods` - An optional parameter specifying the minimum number of periods
///   required to calculate coefficients. If not provided, it defaults to 1.
/// * `use_woodbury` - An optional parameter specifying whether to use Woodbury matrix identity
///   which propagates inv(XTX) directly. If not provided, it defaults to `false`.
/// * `alpha` - An optional L2 regularization parameter. Defaults to 0.
/// * `null_policy` - Specifies which null policy to implement. Defaults upstream to "drop".
/// * `is_valid` - A slice of booleans indicating if each sample is valid.
///
#[allow(clippy::too_many_arguments)]
pub fn solve_rolling_ols(
    y: &Array1<f64>,
    x: &Array2<f64>,
    window_size: usize,
    min_periods: Option<usize>,
    use_woodbury: Option<bool>,
    alpha: Option<f64>,
    free_intercept: bool,
    is_valid: &[bool],
    null_policy: NullPolicy,
) -> Array2<f64> {
    let n = x.shape()[0];
    let k = x.shape()[1]; // Number of independent variables
    let min_periods = min_periods.unwrap_or(min(k, window_size));

    // default to using woodbury if number of features is relatively large.
    let use_woodbury = use_woodbury.unwrap_or(k > 60);
    let mut coefficients = Array2::from_elem((n, k), f64::NAN);
    let alpha = alpha.unwrap_or(0.0);

    // A fixed window expires rows by position. Drop policies instead retain
    // the last window_size valid observations regardless of their positions.
    let fixed = matches!(
        null_policy,
        NullPolicy::DropWindow | NullPolicy::Ignore | NullPolicy::Zero
    );
    let mut rows = VecDeque::<usize>::with_capacity(window_size.min(n));
    let mut state: Option<RollingOLSState> = None;
    let mut beta = Array1::from_elem(k, f64::NAN);
    for i in 0..n {
        let expired = if fixed {
            rows.front().is_some_and(|&first| i - first >= window_size)
        } else {
            is_valid[i] && rows.len() == window_size
        };
        let old = if expired { rows.pop_front() } else { None };
        if is_valid[i] {
            rows.push_back(i);
        }
        if rows.len() < min_periods {
            // Rebuild on recovery. Downdating a Woodbury inverse through an
            // empty or undersized window can corrupt every subsequent fit.
            state = None;
        } else if is_valid[i] || expired {
            if let Some(current) = &mut state {
                if is_valid[i] {
                    current.update(x.row(i), y[i], old.map(|j| x.row(j)), old.map(|j| y[j]));
                } else if let Some(j) = old {
                    current.subtract(x.row(j), y[j]);
                }
                // A singular downdate invalidates the inverse even if the
                // next window will have full rank. Restart from current rows.
                if let RollingOLSState::Woodbury(w) = current {
                    if w.xtx_inv.diag().iter().any(|&v| !v.is_finite() || v <= 0.0) {
                        state = None;
                    }
                }
            }
            let current = state.get_or_insert_with(|| {
                let mut xtx = Array2::<f64>::zeros((k, k));
                let mut xty = Array1::<f64>::zeros(k);
                for &j in &rows {
                    let row = x.row(j);
                    xtx += &outer_product(&row, &row);
                    xty.scaled_add(y[j], &row);
                }
                for j in 0..k - usize::from(free_intercept) {
                    xtx[(j, j)] += alpha;
                }
                if use_woodbury && (alpha > 0.0 || rows.len() >= k) {
                    if let Ok(factor) = xtx.view().into_faer().cholesky(Side::Lower) {
                        let inverse = factor.inverse().as_ref().into_ndarray().to_owned();
                        return RollingOLSState::Woodbury(WoodburyState::new(inverse, xty));
                    }
                }
                RollingOLSState::NonWoodbury(NonWoodburyState::new(xtx, xty))
            });
            beta = current.solve();
        }
        coefficients.row_mut(i).assign(&beta);
    }
    coefficients
}
