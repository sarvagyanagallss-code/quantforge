from dataclasses import dataclass
from typing import Dict
import numpy as np
import pandas as pd
from scipy import stats

from src.config import ASSET_UNIVERSE, DEFAULT_RISK_FREE_RATE, STRESS_SCENARIOS, TRADING_DAYS_PER_YEAR


@dataclass
class PortfolioRiskMetrics:
    cagr: float
    annual_vol: float
    sharpe_ratio: float
    sortino_ratio: float
    calmar_ratio: float
    omega_ratio: float
    max_drawdown: float
    ulcer_index: float
    hist_var_95: float
    param_var_95: float
    cf_var_95: float
    cvar_95: float
    hist_var_99: float
    cvar_99: float
    skewness: float
    excess_kurtosis: float
    win_rate_daily: float
    beta: float
    tracking_error: float
    information_ratio: float


def compute_drawdown_series(returns: pd.Series) -> pd.Series:
    equity = (1.0 + returns).cumprod()
    running_max = equity.cummax()
    return equity / running_max - 1.0


def cornish_fisher_var(returns: pd.Series, alpha: float = 0.05) -> float:
    """
    Modified (Cornish-Fisher) Value-at-Risk adjusting Gaussian quantiles
    for observed skewness (S) and excess kurtosis (K).
    """
    mu = float(returns.mean())
    sigma = float(returns.std(ddof=1))
    s = float(stats.skew(returns))
    k = float(stats.kurtosis(returns))  # excess kurtosis
    z = float(stats.norm.ppf(alpha))
    z_cf = (
        z
        + (z**2 - 1) * s / 6.0
        + (z**3 - 3 * z) * k / 24.0
        - (2 * z**3 - 5 * z) * (s**2) / 36.0
    )
    return -(mu + z_cf * sigma)


def compute_risk_metrics(
    portfolio_returns: pd.Series,
    benchmark_returns: pd.Series,
    rf_annual: float = DEFAULT_RISK_FREE_RATE,
) -> PortfolioRiskMetrics:
    r = portfolio_returns.dropna()
    b = benchmark_returns.reindex(r.index).dropna()
    r = r.reindex(b.index)

    n = len(r)
    rf_daily = rf_annual / TRADING_DAYS_PER_YEAR

    equity = (1.0 + r).cumprod()
    cagr = float(equity.iloc[-1] ** (TRADING_DAYS_PER_YEAR / max(n, 1)) - 1.0)
    ann_vol = float(r.std(ddof=1) * np.sqrt(TRADING_DAYS_PER_YEAR))
    sharpe = (cagr - rf_annual) / ann_vol if ann_vol > 1e-12 else 0.0

    downside = r[r < rf_daily] - rf_daily
    downside_vol = (
        float(np.sqrt(np.mean(downside**2)) * np.sqrt(TRADING_DAYS_PER_YEAR))
        if len(downside) > 0
        else 1e-12
    )
    sortino = (cagr - rf_annual) / downside_vol if downside_vol > 1e-12 else 0.0

    dd = compute_drawdown_series(r)
    max_dd = float(dd.min())
    calmar = cagr / abs(max_dd) if abs(max_dd) > 1e-12 else 0.0
    ulcer_index = float(np.sqrt(np.mean((dd * 100.0) ** 2)))

    # Omega Ratio (ratio of probability-weighted gains to losses above rf_daily)
    excess = r - rf_daily
    gains = float(excess[excess > 0].sum())
    losses = float(-excess[excess < 0].sum())
    omega = gains / losses if losses > 1e-12 else 0.0

    # Tail risk metrics (reported as positive loss percentages)
    hist_var_95 = float(-np.percentile(r, 5))
    hist_var_99 = float(-np.percentile(r, 1))
    param_var_95 = float(-(r.mean() + stats.norm.ppf(0.05) * r.std(ddof=1)))
    cf_var_95 = float(cornish_fisher_var(r, alpha=0.05))

    tail_95 = r[r <= -hist_var_95]
    cvar_95 = float(-tail_95.mean()) if len(tail_95) > 0 else hist_var_95
    tail_99 = r[r <= -hist_var_99]
    cvar_99 = float(-tail_99.mean()) if len(tail_99) > 0 else hist_var_99

    # Benchmark-relative metrics
    cov_rb = float(np.cov(r, b)[0, 1])
    var_b = float(np.var(b, ddof=1))
    beta = cov_rb / var_b if var_b > 1e-12 else 1.0

    active = r - b
    tracking_error = float(active.std(ddof=1) * np.sqrt(TRADING_DAYS_PER_YEAR))
    active_ann = float(active.mean() * TRADING_DAYS_PER_YEAR)
    info_ratio = active_ann / tracking_error if tracking_error > 1e-12 else 0.0

    return PortfolioRiskMetrics(
        cagr=cagr,
        annual_vol=ann_vol,
        sharpe_ratio=sharpe,
        sortino_ratio=sortino,
        calmar_ratio=calmar,
        omega_ratio=omega,
        max_drawdown=max_dd,
        ulcer_index=ulcer_index,
        hist_var_95=hist_var_95,
        param_var_95=param_var_95,
        cf_var_95=cf_var_95,
        cvar_95=cvar_95,
        hist_var_99=hist_var_99,
        cvar_99=cvar_99,
        skewness=float(stats.skew(r)),
        excess_kurtosis=float(stats.kurtosis(r)),
        win_rate_daily=float((r > 0).mean()),
        beta=beta,
        tracking_error=tracking_error,
        information_ratio=info_ratio,
    )


def compute_risk_contributions(
    weights: pd.Series, cov_annual: pd.DataFrame
) -> pd.DataFrame:
    """Euler decomposition of portfolio volatility into Marginal & Component Risk Contributions."""
    w = weights.to_numpy(dtype=float)
    cov = cov_annual.loc[weights.index, weights.index].to_numpy(dtype=float)
    port_vol = float(np.sqrt(w @ cov @ w))
    if port_vol <= 1e-12:
        mrc = np.zeros_like(w)
        crc = np.zeros_like(w)
        pct_rc = np.zeros_like(w)
    else:
        mrc = (cov @ w) / port_vol
        crc = w * mrc
        pct_rc = crc / port_vol

    return pd.DataFrame(
        {
            "Ticker": weights.index,
            "Weight (%)": np.round(w * 100, 2),
            "Marginal Risk (%)": np.round(mrc * 100, 2),
            "Component Risk (%)": np.round(crc * 100, 2),
            "Risk Share (%)": np.round(pct_rc * 100, 2),
        }
    )


def run_stress_tests(
    weights: pd.Series, portfolio_value: float = 100_000.0
) -> pd.DataFrame:
    """Apply institutional macro shock scenarios to current portfolio weights."""
    rows = []
    for scenario_name, sector_shocks in STRESS_SCENARIOS.items():
        port_shock = 0.0
        worst_ticker = ""
        worst_contrib = 0.0
        for ticker, weight in weights.items():
            meta = ASSET_UNIVERSE.get(str(ticker))
            sector = meta.sector if meta else "Broad Market"
            shock = sector_shocks.get(sector, sector_shocks.get("Broad Market", -0.20))
            contrib = float(weight) * shock
            port_shock += contrib
            if contrib < worst_contrib:
                worst_contrib = contrib
                worst_ticker = str(ticker)

        rows.append(
            {
                "Scenario": scenario_name,
                "Portfolio Impact (%)": round(port_shock * 100, 2),
                "Estimated P&L ($)": round(port_shock * portfolio_value, 0),
                "Primary Drag": worst_ticker or "None",
            }
        )
    return pd.DataFrame(rows)


def compute_rolling_metrics(
    portfolio_returns: pd.Series,
    benchmark_returns: pd.Series,
    window: int = 63,
    rf_annual: float = DEFAULT_RISK_FREE_RATE,
) -> pd.DataFrame:
    """Compute rolling volatility, rolling Sharpe ratio, and rolling market beta."""
    r = portfolio_returns.dropna()
    b = benchmark_returns.reindex(r.index).dropna()
    r = r.reindex(b.index)

    roll_vol = r.rolling(window).std() * np.sqrt(TRADING_DAYS_PER_YEAR)
    roll_ret = r.rolling(window).mean() * TRADING_DAYS_PER_YEAR
    roll_sharpe = (roll_ret - rf_annual) / roll_vol.replace(0, np.nan)
    roll_cov = r.rolling(window).cov(b)
    roll_var = b.rolling(window).var().replace(0, np.nan)
    roll_beta = roll_cov / roll_var

    return pd.DataFrame(
        {
            "Rolling Volatility (%)": (roll_vol * 100).round(2),
            "Rolling Sharpe": roll_sharpe.round(2),
            "Rolling Beta": roll_beta.round(2),
        },
        index=r.index,
    ).dropna()
