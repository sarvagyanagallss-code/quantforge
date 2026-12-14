from dataclasses import dataclass
from typing import Dict, List
import numpy as np
import pandas as pd

from src.config import DEFAULT_RISK_FREE_RATE
from src.optimizer import (
    estimate_covariance,
    estimate_expected_returns,
    optimize_equal_weight,
    optimize_hrp,
    optimize_max_sharpe,
    optimize_min_variance,
    optimize_risk_parity,
)
from src.risk_engine import compute_drawdown_series, compute_risk_metrics


@dataclass
class BacktestOutput:
    equity_curves: pd.DataFrame
    drawdowns: pd.DataFrame
    daily_returns: pd.DataFrame
    leaderboard: pd.DataFrame
    turnover_by_strategy: Dict[str, float]


def run_walk_forward_backtest(
    asset_returns: pd.DataFrame,
    benchmark_returns: pd.Series,
    rebalance_freq: str = "M",
    lookback_days: int = 126,
    tx_cost_bps: float = 10.0,
    max_weight: float = 0.35,
    rf_annual: float = DEFAULT_RISK_FREE_RATE,
) -> BacktestOutput:
    """
    Out-of-sample Walk-Forward Backtester across 5 institutional allocation engines:
      1. Equal Weight (1/N)
      2. Minimum Variance (Ledoit-Wolf)
      3. Max Sharpe (Markowitz + Ledoit-Wolf)
      4. Risk Parity (Equal Risk Contribution)
      5. Hierarchical Risk Parity (HRP)
    Accounts for periodic rebalancing turnover and round-trip transaction costs (bps).
    """
    tickers = list(asset_returns.columns)
    dates = asset_returns.index
    if len(dates) <= lookback_days + 20:
        lookback_days = max(30, len(dates) // 3)

    step = 21 if rebalance_freq == "M" else 63
    rebalance_indices = set(range(lookback_days, len(dates), step))

    strategies = [
        "Equal Weight (1/N)",
        "Min Variance",
        "Max Sharpe",
        "Risk Parity (ERC)",
        "Hierarchical Risk Parity",
    ]

    current_weights: Dict[str, np.ndarray] = {
        s: np.ones(len(tickers)) / len(tickers) for s in strategies
    }
    strat_returns: Dict[str, List[float]] = {s: [] for s in strategies}
    turnover_log: Dict[str, List[float]] = {s: [] for s in strategies}

    oos_dates = dates[lookback_days:]
    cost_rate = tx_cost_bps / 10_000.0

    for t in range(lookback_days, len(dates)):
        if t in rebalance_indices:
            window = asset_returns.iloc[t - lookback_days : t]
            cov = estimate_covariance(window, use_shrinkage=True)
            mu = estimate_expected_returns(window)

            new_weights = {
                "Equal Weight (1/N)": optimize_equal_weight(tickers).to_numpy(),
                "Min Variance": optimize_min_variance(cov, max_weight=max_weight).to_numpy(),
                "Max Sharpe": optimize_max_sharpe(
                    mu, cov, rf=rf_annual, max_weight=max_weight
                ).to_numpy(),
                "Risk Parity (ERC)": optimize_risk_parity(cov, max_weight=max_weight).to_numpy(),
                "Hierarchical Risk Parity": optimize_hrp(window, cov=cov).to_numpy(),
            }

            for s in strategies:
                turnover = float(np.sum(np.abs(new_weights[s] - current_weights[s])))
                turnover_log[s].append(turnover)
                current_weights[s] = new_weights[s]
                tc_drag = turnover * cost_rate
                day_r = float(asset_returns.iloc[t].to_numpy() @ current_weights[s]) - tc_drag
                strat_returns[s].append(day_r)
        else:
            r_vec = asset_returns.iloc[t].to_numpy()
            for s in strategies:
                day_r = float(r_vec @ current_weights[s])
                strat_returns[s].append(day_r)
                # Drift weights naturally between rebalances
                drifted = current_weights[s] * (1.0 + r_vec)
                denom = drifted.sum()
                if denom > 1e-12:
                    current_weights[s] = drifted / denom

    daily_ret_df = pd.DataFrame(strat_returns, index=oos_dates)
    bench_oos = benchmark_returns.reindex(oos_dates).fillna(0.0)
    daily_ret_df["Benchmark (SPY)"] = bench_oos

    equity_df = (1.0 + daily_ret_df).cumprod() * 100.0
    dd_df = pd.DataFrame(
        {col: compute_drawdown_series(daily_ret_df[col]) * 100.0 for col in daily_ret_df.columns},
        index=oos_dates,
    )

    rebal_per_year = 12.0 if rebalance_freq == "M" else 4.0
    avg_ann_turnover: Dict[str, float] = {}
    leaderboard_rows = []

    for col in daily_ret_df.columns:
        m = compute_risk_metrics(daily_ret_df[col], bench_oos, rf_annual=rf_annual)
        ann_to = (
            float(np.mean(turnover_log[col]) * rebal_per_year * 100.0)
            if col in turnover_log and turnover_log[col]
            else 0.0
        )
        avg_ann_turnover[col] = round(ann_to, 1)
        leaderboard_rows.append(
            {
                "Strategy": col,
                "CAGR (%)": round(m.cagr * 100, 2),
                "Volatility (%)": round(m.annual_vol * 100, 2),
                "Sharpe": round(m.sharpe_ratio, 2),
                "Sortino": round(m.sortino_ratio, 2),
                "Max DD (%)": round(m.max_drawdown * 100, 2),
                "CVaR 95% (%)": round(m.cvar_95 * 100, 2),
                "Ann. Turnover (%)": round(ann_to, 1),
            }
        )

    leaderboard = pd.DataFrame(leaderboard_rows).sort_values("Sharpe", ascending=False)
    return BacktestOutput(
        equity_curves=equity_df,
        drawdowns=dd_df,
        daily_returns=daily_ret_df,
        leaderboard=leaderboard,
        turnover_by_strategy=avg_ann_turnover,
    )
