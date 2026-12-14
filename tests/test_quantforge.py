import numpy as np
import pandas as pd

from src.backtester import run_walk_forward_backtest
from src.config import BENCHMARK_TICKER, DEFAULT_TICKERS
from src.factor_model import run_factor_regression
from src.market_data import compute_returns, simulate_regime_market_data
from src.ml_alpha import detect_volatility_regimes, train_and_evaluate_alpha_models
from src.monte_carlo import run_monte_carlo_simulation
from src.optimizer import (
    estimate_covariance,
    estimate_expected_returns,
    optimize_black_litterman,
    optimize_equal_weight,
    optimize_hrp,
    optimize_max_sharpe,
    optimize_min_variance,
    optimize_risk_parity,
)
from src.risk_engine import compute_risk_contributions, compute_risk_metrics, run_stress_tests


def _sample_data():
    prices, _ = simulate_regime_market_data(DEFAULT_TICKERS, n_years=3, seed=42)
    asset_p = prices[DEFAULT_TICKERS]
    bench_p = prices[BENCHMARK_TICKER]
    asset_r = compute_returns(asset_p)
    bench_r = compute_returns(bench_p.to_frame())[BENCHMARK_TICKER]
    return asset_p, bench_p, asset_r, bench_r


def test_all_optimizers_produce_valid_simplex_weights():
    _, _, asset_r, _ = _sample_data()
    cov = estimate_covariance(asset_r, use_shrinkage=True)
    mu = estimate_expected_returns(asset_r)

    portfolios = [
        optimize_equal_weight(DEFAULT_TICKERS),
        optimize_min_variance(cov, max_weight=0.35),
        optimize_max_sharpe(mu, cov, max_weight=0.35),
        optimize_risk_parity(cov, max_weight=0.40),
        optimize_hrp(asset_r, cov=cov),
        optimize_black_litterman(cov, views={"AAPL": 0.18, "NVDA": 0.25}, max_weight=0.35)[0],
    ]
    for w in portfolios:
        assert np.isclose(w.sum(), 1.0, atol=1e-4)
        assert (w >= -1e-6).all()


def test_risk_metrics_and_euler_decomposition():
    _, _, asset_r, bench_r = _sample_data()
    cov = estimate_covariance(asset_r, use_shrinkage=True)
    w = optimize_hrp(asset_r, cov=cov)
    port_r = asset_r @ w

    rm = compute_risk_metrics(port_r, bench_r)
    assert rm.cvar_95 >= rm.hist_var_95 - 1e-6
    assert rm.cvar_99 >= rm.cvar_95 - 1e-6
    assert rm.max_drawdown <= 0.0

    rc = compute_risk_contributions(w, cov)
    assert np.isclose(rc["Risk Share (%)"].sum(), 100.0, atol=0.2)

    stress = run_stress_tests(w, portfolio_value=100_000.0)
    assert len(stress) >= 4


def test_factor_regression_variance_decomposition():
    _, _, asset_r, bench_r = _sample_data()
    w = optimize_equal_weight(DEFAULT_TICKERS)
    port_r = asset_r @ w
    fa = run_factor_regression(port_r, asset_r, bench_r)
    assert 0.0 <= fa.r_squared <= 1.0
    assert np.isclose(
        fa.systematic_var_share_pct + fa.idiosyncratic_var_share_pct, 100.0, atol=0.2
    )


def test_ml_alpha_and_gmm_regimes():
    asset_p, bench_p, _, _ = _sample_data()
    ml_rep = train_and_evaluate_alpha_models(asset_p, bench_p, horizon_days=21)
    assert len(ml_rep.model_comparison) == 3
    assert len(ml_rep.latest_predictions) == len(DEFAULT_TICKERS)

    reg = detect_volatility_regimes(bench_p)
    assert reg.current_regime in {"Low-Vol Bull", "Normal Regime", "High-Vol Stress"}
    assert len(reg.regime_summary) == 3


def test_walk_forward_backtest_and_monte_carlo():
    _, _, asset_r, bench_r = _sample_data()
    bt = run_walk_forward_backtest(
        asset_r, bench_r, rebalance_freq="Q", lookback_days=126, tx_cost_bps=10.0
    )
    assert len(bt.leaderboard) == 6  # 5 strategies + SPY benchmark
    assert (bt.equity_curves.iloc[0] > 0).all()

    cov = estimate_covariance(asset_r, use_shrinkage=True)
    mu = estimate_expected_returns(asset_r)
    w = optimize_hrp(asset_r, cov=cov)
    mc = run_monte_carlo_simulation(
        w, mu, cov, initial_capital=100_000.0, horizon_years=2, n_simulations=300
    )
    assert mc.p05_terminal <= mc.median_terminal <= mc.p95_terminal
    assert mc.terminal_cvar_95 <= mc.p05_terminal + 1e-6
