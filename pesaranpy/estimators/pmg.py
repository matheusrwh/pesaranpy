import numpy as np
from dataclasses import dataclass
import warnings


@dataclass(frozen=True)
class PooledMeanGroup:
    long_run_coef: np.ndarray
    long_run_se: np.ndarray
    long_run_vcov: np.ndarray
    speed_adjust: float
    speed_adjust_se: float
    speed_adjust_individual: dict
    short_run_coef: np.ndarray
    short_run_se: np.ndarray
    sigma2_individual: dict
    log_likelihood: float
    n_iterations: int
    converged: bool
    n_units: int
    n_obs: int
    dep_var: str
    long_run_names: list
    short_run_names: list


def _annihilator_projection(W: np.ndarray, v: np.ndarray) -> np.ndarray:
    if W.shape[1] == 0:
        return v
    Q, _ = np.linalg.qr(W)
    return v - Q @ (Q.T @ v)


def _profile_nll(theta_s, pre_s):
    """Concentrated negative log-likelihood (constants dropped) and its
    gradient at the scaled long-run vector. By the envelope theorem, the
    gradient treats phi_i and sigma_i^2 at their concentrated values."""
    total = 0.0
    grad = np.zeros_like(theta_s)
    for p in pre_s:
        H_xi = p["H_ylag"] - p["H_Xs"] @ theta_s
        den = H_xi @ H_xi
        if den < 1e-300:
            return np.inf, grad
        phi_i = (H_xi @ p["H_dy"]) / den
        e = p["H_dy"] - phi_i * H_xi
        ss = max(e @ e, 1e-300)
        total += 0.5 * p["T_i"] * np.log(ss / p["T_i"])
        grad += (p["T_i"] / ss) * phi_i * (p["H_Xs"].T @ e)
    return total, grad


def estimate_pmg(
        design: dict,
        max_iter: int = 1000,
        tol: float = 1e-6,
        initial_theta: np.ndarray | None = None,
        n_starts: int = 50,
        seed: int = 0) -> PooledMeanGroup:
    """PMG estimator (Pesaran, Shin & Smith, 1999) by maximum likelihood.

    The concentrated likelihood of the PMG model is often multimodal, and
    starting from the MG estimate can lead to spurious optima (for example,
    speeds of adjustment close to zero with explosive long-run coefficients).
    The long-run vector is therefore estimated by maximising the concentrated
    log-likelihood with BFGS from several starting points (MG estimate, zero,
    ``initial_theta`` if given, and ``n_starts`` random draws with a fixed
    ``seed``), with the long-run regressors rescaled to unit standard
    deviation. The solution with the highest likelihood is retained.
    Standard errors of the long-run coefficients come from the inverse of
    A = sum_i (phi_i^2 / s_i^2) X_i' M_Wi X_i (Pesaran, Shin and Smith,
    1999), where s_i^2 is the residual variance corrected for the
    unit-specific regressors; this matches the output of Stata's xtpmg.
    """
    from scipy.optimize import minimize

    by_unit = design['by_unit']
    units = list(by_unit.keys())
    k_long = len(design["long_run_names"])
    N = len(units)

    X_all = np.vstack([by_unit[u]["X_long"] for u in units])
    scale = X_all.std(axis=0)
    scale[scale == 0] = 1.0

    pre = {}
    for u in units:
        d = by_unit[u]
        T_i = d["T_eff"]
        W_i = np.column_stack([d["SR"], np.ones(T_i)])
        H_dy = _annihilator_projection(W_i, d["dy"])
        H_ylag = _annihilator_projection(W_i, d["y_lag"])
        H_X = _annihilator_projection(W_i, d["X_long"])
        pre[u] = {
            "T_i": T_i, "W_i": W_i,
            "dy": d["dy"], "y_lag": d["y_lag"], "X": d["X_long"],
            "H_dy": H_dy, "H_ylag": H_ylag, "H_X": H_X,
            "H_Xs": H_X / scale,
        }
    pre_s = [pre[u] for u in units]

    # Starting values (in the original units)
    starts = []
    if initial_theta is not None:
        theta0 = np.asarray(initial_theta, dtype=float).ravel()
        if theta0.shape != (k_long,):
            raise ValueError(
                f"initial_theta must have shape ({k_long},), got {theta0.shape}"
            )
        starts.append(theta0)
    try:
        from pesaranpy.estimators.mg import estimate_mean_group
        starts.append(estimate_mean_group(design).long_run_coef.copy())
    except RuntimeError as exc:
        warnings.warn(f"MG initialization failed ({exc}).", RuntimeWarning, stacklevel=2)
    starts.append(np.zeros(k_long))
    rng = np.random.default_rng(seed)
    starts_s = [t * scale for t in starts]
    starts_s += [rng.normal(0.0, 0.03, k_long) for _ in range(n_starts)]

    f = lambda ts: _profile_nll(ts, pre_s)
    best = None
    n_iterations = 0
    for t0 in starts_s:
        if not np.isfinite(f(t0)[0]):
            continue
        res = minimize(f, t0, jac=True, method="BFGS",
                       options={"gtol": tol, "maxiter": max_iter})
        n_iterations += res.nit
        if best is None or res.fun < best.fun - 1e-10:
            best = res
    if best is None:
        raise RuntimeError("PMG likelihood could not be evaluated at any starting value.")

    theta_s = best.x
    theta = theta_s / scale
    converged = bool(best.success) or (
        np.linalg.norm(best.jac, np.inf) < 1e-6 * max(1.0, abs(best.fun)))

    phi, sigma2 = {}, {}
    A = np.zeros((k_long, k_long))
    for u in units:
        p = pre[u]
        H_xi = p["H_ylag"] - p["H_X"] @ theta
        phi_i = (H_xi @ p["H_dy"]) / (H_xi @ H_xi)
        e = p["H_dy"] - phi_i * H_xi
        s2 = max(e @ e / p["T_i"], 1e-10)
        phi[u], sigma2[u] = phi_i, s2
        # Small-sample variance (unit-specific regressors: short run,
        # intercept and phi_i), used only for the long-run VCOV
        dof = max(p["T_i"] - p["W_i"].shape[1] - 1, 1)
        s2_dof = max(e @ e / dof, 1e-10)
        A += (phi_i**2 / s2_dof) * (p["X"].T @ p["H_X"])

    # Coeficientes de curto prazo por unidade após convergência
    sr_individual = []
    for u in units:
        p = pre[u]
        xi = p["y_lag"] - p["X"] @ theta
        residual = p["dy"] - phi[u] * xi
        if p["W_i"].shape[1] > 0:
            sr_full, *_ = np.linalg.lstsq(p["W_i"], residual, rcond=None)
            sr_individual.append(sr_full[:-1])

    sr_matrix = np.array(sr_individual) if sr_individual else np.empty((N, 0))
    sr_mean = sr_matrix.mean(axis=0) if sr_matrix.size else np.array([])
    sr_se = (
        np.sqrt(((sr_matrix - sr_mean) ** 2).sum(axis=0) / (N * (N - 1)))
        if sr_matrix.size else np.array([])
    )

    # VCOV de θ: inversa da matriz de informação concentrada (PSS 1999; xtpmg)
    try:
        vcov_theta = np.linalg.inv(A)
        theta_se = np.sqrt(np.diag(vcov_theta))
    except np.linalg.LinAlgError:
        vcov_theta = np.full((k_long, k_long), np.nan)
        theta_se = np.full(k_long, np.nan)

    # SE de φ via variância empírica entre unidades
    phi_arr = np.array([phi[u] for u in units])
    phi_mean = phi_arr.mean()
    phi_se = np.sqrt(((phi_arr - phi_mean) ** 2).sum() / (N * (N - 1)))

    # Log-verossimilhança concentrada no ótimo
    ll = 0.0
    for u in units:
        p = pre[u]
        s2 = sigma2[u]
        T_i = p["T_i"]
        xi = p["y_lag"] - p["X"] @ theta
        e = p["dy"] - phi[u] * xi
        H_e = p["H_dy"] - phi[u] * (p["H_ylag"] - p["H_X"] @ theta)
        ll += -0.5 * T_i * np.log(2 * np.pi * s2) - 0.5 * (e @ H_e) / s2

    n_obs = sum(pre[u]["T_i"] for u in units)

    return PooledMeanGroup(
        long_run_coef=theta,
        long_run_se=theta_se,
        long_run_vcov=vcov_theta,
        speed_adjust=phi_mean,
        speed_adjust_se=phi_se,
        speed_adjust_individual=phi,
        short_run_coef=sr_mean,
        short_run_se=sr_se,
        sigma2_individual=sigma2,
        log_likelihood=ll,
        n_iterations=n_iterations,
        converged=converged,
        n_units=N,
        n_obs=n_obs,
        dep_var=design["dep_var"],
        long_run_names=design["long_run_names"],
        short_run_names=design["short_run_names"],
    )
