from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.optimize import minimize
from scipy.spatial.distance import squareform
from sklearn.covariance import LedoitWolf

from src.config import ASSET_UNIVERSE, DEFAULT_RISK_FREE_RATE, TRADING_DAYS_PER_YEAR


def estimate_covariance(
    returns: pd.DataFrame, use_shrinkage: bool = True
) -> pd.DataFrame:
    """Estimate annualized covariance matrix using Ledoit-Wolf shrinkage or sample cov."""
    if use_shrinkage and len(returns) > len(returns.columns) + 2:
        lw = LedoitWolf().fit(returns.to_numpy())
        cov = lw.covariance_ * TRADING_DAYS_PER_YEAR
    else:
        cov = returns.cov().to_numpy() * TRADING_DAYS_PER_YEAR
    # Numerical stability ridge
    cov = cov + np.eye(cov.shape[0]) * 1e-8
    return pd.DataFrame(cov, index=returns.columns, columns=returns.columns)


def estimate_expected_returns(returns: pd.DataFrame) -> pd.Series:
    """Annualized geometric mean return estimate."""
    compounded = (1.0 + returns).prod()
    n_years = len(returns) / TRADING_DAYS_PER_YEAR
    return (compounded ** (1.0 / max(n_years, 1e-6)) - 1.0).clip(-0.5, 1.0)


def _portfolio_stats(
    weights: np.ndarray,
    mu: np.ndarray,
    cov: np.ndarray,
    rf: float = DEFAULT_RISK_FREE_RATE,
) -> Tuple[float, float, float]:
    ret = float(weights @ mu)
    vol = float(np.sqrt(weights @ cov @ weights))
    sharpe = (ret - rf) / vol if vol > 1e-12 else 0.0
    return ret, vol, sharpe


def optimize_equal_weight(tickers: List[str]) -> pd.Series:
    n = len(tickers)
    return pd.Series(np.ones(n) / n, index=tickers)


def optimize_min_variance(
    cov: pd.DataFrame, max_weight: float = 0.35
) -> pd.Series:
    tickers = list(cov.columns)
    n = len(tickers)
    cov_arr = cov.to_numpy()
    w0 = np.ones(n) / n
    bounds = [(0.0, max(max_weight, 1.0 / n + 0.01))] * n
    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]

    res = minimize(
        lambda w: float(w @ cov_arr @ w),
        w0,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"ftol": 1e-10, "maxiter": 500},
    )
    w = res.x if res.success else w0
    w = np.clip(w, 0.0, 1.0)
    return pd.Series(w / w.sum(), index=tickers)


def optimize_max_sharpe(
    mu: pd.Series,
    cov: pd.DataFrame,
    rf: float = DEFAULT_RISK_FREE_RATE,
    max_weight: float = 0.35,
) -> pd.Series:
    tickers = list(cov.columns)
    n = len(tickers)
    mu_arr = mu.loc[tickers].to_numpy()
    cov_arr = cov.to_numpy()
    w0 = np.ones(n) / n
    bounds = [(0.0, max(max_weight, 1.0 / n + 0.01))] * n
    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]

    def neg_sharpe(w: np.ndarray) -> float:
        ret, vol, sharpe = _portfolio_stats(w, mu_arr, cov_arr, rf)
        return -sharpe

    res = minimize(
        neg_sharpe,
        w0,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"ftol": 1e-10, "maxiter": 500},
    )
    w = res.x if res.success else w0
    w = np.clip(w, 0.0, 1.0)
    return pd.Series(w / w.sum(), index=tickers)


def optimize_risk_parity(
    cov: pd.DataFrame, max_weight: float = 0.40
) -> pd.Series:
    """Equal Risk Contribution (ERC) portfolio via nonlinear least squares."""
    tickers = list(cov.columns)
    n = len(tickers)
    cov_arr = cov.to_numpy()
    w0 = np.ones(n) / n
    bounds = [(1e-4, max(max_weight, 1.0 / n + 0.05))] * n
    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]

    def erc_objective(w: np.ndarray) -> float:
        port_var = float(w @ cov_arr @ w)
        if port_var <= 1e-12:
            return 0.0
        mrc = cov_arr @ w
        rc = w * mrc
        target = port_var / n
        return float(np.sum((rc - target) ** 2))

    res = minimize(
        erc_objective,
        w0,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"ftol": 1e-12, "maxiter": 600},
    )
    w = res.x if res.success else w0
    w = np.clip(w, 0.0, 1.0)
    return pd.Series(w / w.sum(), index=tickers)


def _cluster_variance(cov: pd.DataFrame, cluster_items: List[str]) -> float:
    sub_cov = cov.loc[cluster_items, cluster_items]
    inv_diag = 1.0 / np.diag(sub_cov.to_numpy())
    ivp_w = inv_diag / inv_diag.sum()
    return float(ivp_w @ sub_cov.to_numpy() @ ivp_w)


def optimize_hrp(returns: pd.DataFrame, cov: Optional[pd.DataFrame] = None) -> pd.Series:
    """
    Hierarchical Risk Parity (Marcos López de Prado, 2016):
    1. Correlation distance matrix d_ij = sqrt(0.5 * (1 - rho_ij))
    2. Agglomerative hierarchical clustering (Ward linkage)
    3. Quasi-diagonalization (seriation via dendrogram leaf order)
    4. Recursive bisection using inverse cluster variance allocation
    """
    tickers = list(returns.columns)
    if len(tickers) <= 1:
        return pd.Series([1.0], index=tickers)

    if cov is None:
        cov = estimate_covariance(returns, use_shrinkage=True)

    corr = returns.corr().clip(-1.0, 1.0)
    dist = np.sqrt(np.clip(0.5 * (1.0 - corr.to_numpy()), 0.0, 1.0))
    np.fill_diagonal(dist, 0.0)
    condensed = squareform(dist, checks=False)

    link = linkage(condensed, method="ward")
    sort_ix = list(leaves_list(link))
    sorted_tickers = [tickers[i] for i in sort_ix]

    weights = pd.Series(1.0, index=sorted_tickers)
    clusters: List[List[str]] = [sorted_tickers]

    while clusters:
        next_clusters = []
        for cluster in clusters:
            if len(cluster) <= 1:
                continue
            mid = len(cluster) // 2
            left = cluster[:mid]
            right = cluster[mid:]
            var_left = _cluster_variance(cov, left)
            var_right = _cluster_variance(cov, right)
            alpha = 1.0 - var_left / max(var_left + var_right, 1e-12)
            weights[left] *= alpha
            weights[right] *= 1.0 - alpha
            if len(left) > 1:
                next_clusters.append(left)
            if len(right) > 1:
                next_clusters.append(right)
        clusters = next_clusters

    weights = weights.reindex(tickers)
    return weights / weights.sum()


def optimize_black_litterman(
    cov: pd.DataFrame,
    views: Dict[str, float],
    view_confidence: float = 0.65,
    risk_aversion: float = 2.5,
    tau: float = 0.05,
    rf: float = DEFAULT_RISK_FREE_RATE,
    max_weight: float = 0.35,
) -> Tuple[pd.Series, pd.Series, pd.Series]:
    """
    Black-Litterman Posterior Expected Returns & Optimal Weights:
      Pi = delta * Sigma * w_mkt
      mu_BL = [(tau*Sigma)^-1 + P^T Omega^-1 P]^-1 [(tau*Sigma)^-1 Pi + P^T Omega^-1 Q]
    Returns (bl_weights, prior_returns, posterior_returns).
    """
    tickers = list(cov.columns)
    sigma = cov.to_numpy()
    raw_mkt = np.array(
        [ASSET_UNIVERSE[t].market_cap_weight if t in ASSET_UNIVERSE else 1.0 for t in tickers],
        dtype=float,
    )
    w_mkt = raw_mkt / raw_mkt.sum()

    # Market-implied equilibrium excess returns
    pi = risk_aversion * (sigma @ w_mkt) + rf

    valid_views = {k: v for k, v in views.items() if k in tickers}
    if not valid_views:
        prior = pd.Series(pi, index=tickers)
        w = optimize_max_sharpe(prior, cov, rf=rf, max_weight=max_weight)
        return w, prior, prior

    k_views = len(valid_views)
    P = np.zeros((k_views, len(tickers)), dtype=float)
    Q = np.zeros(k_views, dtype=float)
    for idx, (tkr, expected_ret) in enumerate(valid_views.items()):
        P[idx, tickers.index(tkr)] = 1.0
        Q[idx] = expected_ret

    # Uncertainty matrix Omega scaled inversely with confidence
    conf_scale = max((1.0 - view_confidence) / max(view_confidence, 0.05), 0.05)
    omega_diag = np.diag(P @ (tau * sigma) @ P.T) * conf_scale
    omega = np.diag(np.maximum(omega_diag, 1e-6))

    tau_sigma_inv = np.linalg.inv(tau * sigma)
    omega_inv = np.linalg.inv(omega)

    posterior_cov_term = np.linalg.inv(tau_sigma_inv + P.T @ omega_inv @ P)
    posterior_mu = posterior_cov_term @ (tau_sigma_inv @ pi + P.T @ omega_inv @ Q)
    posterior_sigma = pd.DataFrame(
        sigma + posterior_cov_term, index=tickers, columns=tickers
    )

    prior_s = pd.Series(pi, index=tickers)
    post_s = pd.Series(posterior_mu, index=tickers)
    w_bl = optimize_max_sharpe(post_s, posterior_sigma, rf=rf, max_weight=max_weight)
    return w_bl, prior_s, post_s


def compute_efficient_frontier(
    mu: pd.Series,
    cov: pd.DataFrame,
    n_points: int = 28,
    max_weight: float = 0.45,
) -> pd.DataFrame:
    """Trace the Markowitz Efficient Frontier via constrained quadratic optimization."""
    tickers = list(cov.columns)
    n = len(tickers)
    mu_arr = mu.loc[tickers].to_numpy()
    cov_arr = cov.to_numpy()
    bounds = [(0.0, max(max_weight, 1.0 / n + 0.02))] * n

    w_min = optimize_min_variance(cov, max_weight=max_weight).to_numpy()
    min_ret = float(w_min @ mu_arr)
    max_ret = float(np.sort(mu_arr)[-max(1, int(np.ceil(1.0 / max_weight))):].mean())
    if max_ret <= min_ret + 1e-4:
        max_ret = min_ret + 0.05

    targets = np.linspace(min_ret, max_ret, n_points)
    points = []
    for target in targets:
        constraints = [
            {"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
            {"type": "eq", "fun": lambda w, t=target: float(w @ mu_arr) - t},
        ]
        res = minimize(
            lambda w: float(w @ cov_arr @ w),
            w_min,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"ftol": 1e-9, "maxiter": 300},
        )
        if res.success:
            ret, vol, sharpe = _portfolio_stats(res.x, mu_arr, cov_arr)
            points.append(
                {
                    "Expected Return (%)": round(ret * 100, 2),
                    "Volatility (%)": round(vol * 100, 2),
                    "Sharpe Ratio": round(sharpe, 2),
                }
            )
    return pd.DataFrame(points)
