from dataclasses import dataclass
import numpy as np
import pandas as pd

from src.config import TRADING_DAYS_PER_YEAR


@dataclass
class MonteCarloResult:
    percentile_paths: pd.DataFrame
    terminal_values: np.ndarray
    median_terminal: float
    p05_terminal: float
    p95_terminal: float
    prob_loss_pct: float
    prob_goal_pct: float
    terminal_cvar_95: float


def run_monte_carlo_simulation(
    weights: pd.Series,
    mu_annual: pd.Series,
    cov_annual: pd.DataFrame,
    initial_capital: float = 100_000.0,
    horizon_years: int = 3,
    n_simulations: int = 1000,
    fat_tails: bool = True,
    target_multiple: float = 1.35,
    seed: int = 42,
) -> MonteCarloResult:
    """
    Correlated multi-asset Monte Carlo wealth projection using Cholesky decomposition
    of the annualized covariance matrix, with optional Student-t (df=6) fat-tail shocks.
    """
    rng = np.random.default_rng(seed)
    tickers = list(weights.index)
    w = weights.to_numpy(dtype=float)
    mu = mu_annual.loc[tickers].to_numpy(dtype=float)
    cov = cov_annual.loc[tickers, tickers].to_numpy(dtype=float)

    n_steps = horizon_years * TRADING_DAYS_PER_YEAR
    dt = 1.0 / TRADING_DAYS_PER_YEAR

    # Daily Cholesky factor
    cov_daily = cov * dt
    eigvals, eigvecs = np.linalg.eigh(cov_daily)
    eigvals = np.maximum(eigvals, 1e-10)
    cov_pd = eigvecs @ np.diag(eigvals) @ eigvecs.T
    chol = np.linalg.cholesky(cov_pd)

    mu_daily = mu * dt
    n_assets = len(tickers)

    if fat_tails:
        df = 6
        z = rng.standard_t(df=df, size=(n_simulations, n_steps, n_assets)) / np.sqrt(df / (df - 2))
    else:
        z = rng.standard_normal(size=(n_simulations, n_steps, n_assets))

    # Correlated daily asset returns -> portfolio daily returns
    asset_rets = mu_daily + np.einsum("ijk,lk->ijl", z, chol)
    port_rets = np.clip(np.einsum("ijl,l->ij", asset_rets, w), -0.40, 0.40)

    wealth_paths = initial_capital * np.cumprod(1.0 + port_rets, axis=1)
    wealth_paths = np.column_stack([np.full(n_simulations, initial_capital), wealth_paths])

    percentiles = np.percentile(wealth_paths, [5, 25, 50, 75, 95], axis=0)
    days = np.arange(n_steps + 1)
    pct_df = pd.DataFrame(
        {
            "Trading Day": days,
            "P05 (Bear)": percentiles[0],
            "P25": percentiles[1],
            "P50 (Median)": percentiles[2],
            "P75": percentiles[3],
            "P95 (Bull)": percentiles[4],
        }
    )

    terminal = wealth_paths[:, -1]
    p05 = float(np.percentile(terminal, 5))
    tail = terminal[terminal <= p05]
    cvar_95 = float(tail.mean()) if len(tail) > 0 else p05

    return MonteCarloResult(
        percentile_paths=pct_df,
        terminal_values=terminal,
        median_terminal=round(float(np.median(terminal)), 0),
        p05_terminal=round(p05, 0),
        p95_terminal=round(float(np.percentile(terminal, 95)), 0),
        prob_loss_pct=round(float(np.mean(terminal < initial_capital) * 100.0), 1),
        prob_goal_pct=round(
            float(np.mean(terminal >= initial_capital * target_multiple) * 100.0), 1
        ),
        terminal_cvar_95=round(cvar_95, 0),
    )
