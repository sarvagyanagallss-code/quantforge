import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.backtester import run_walk_forward_backtest
from src.config import (
    ASSET_UNIVERSE,
    BENCHMARK_TICKER,
    DEFAULT_RISK_FREE_RATE,
    DEFAULT_TICKERS,
)
from src.factor_model import run_factor_regression
from src.market_data import compute_returns, fetch_market_data
from src.ml_alpha import detect_volatility_regimes, train_and_evaluate_alpha_models
from src.monte_carlo import run_monte_carlo_simulation
from src.optimizer import (
    compute_efficient_frontier,
    estimate_covariance,
    estimate_expected_returns,
    optimize_black_litterman,
    optimize_equal_weight,
    optimize_hrp,
    optimize_max_sharpe,
    optimize_min_variance,
    optimize_risk_parity,
)
from src.risk_engine import (
    compute_drawdown_series,
    compute_risk_contributions,
    compute_risk_metrics,
    compute_rolling_metrics,
    run_stress_tests,
)

st.set_page_config(
    page_title="QuantForge — Quantitative Portfolio, Risk & ML Terminal",
    layout="wide",
)


@st.cache_data(show_spinner=False)
def load_prices(tickers_tuple, n_years: int, use_live: bool):
    return fetch_market_data(list(tickers_tuple), n_years=n_years, use_live_data=use_live)


st.title("QuantForge: Quantitative Portfolio, Risk & ML Backtesting Terminal")
st.caption(
    "Multi-strategy portfolio optimization (Markowitz, ERC, HRP, Black-Litterman), OLS factor attribution, "
    "walk-forward ML alpha forecasting, GMM volatility regimes, and correlated Monte Carlo stress testing."
)

# --- SIDEBAR CONTROLS ---
st.sidebar.header("Universe & Market Engine")
available_tickers = [t for t in ASSET_UNIVERSE if t != BENCHMARK_TICKER]
selected_tickers = st.sidebar.multiselect(
    "Asset Universe (pick 4+)",
    available_tickers,
    default=DEFAULT_TICKERS,
)
if len(selected_tickers) < 3:
    st.warning("Select at least 3 assets from the sidebar to run multi-asset optimization.")
    st.stop()

n_years = st.sidebar.slider("History Window (Years)", 2, 7, 5)
use_live = st.sidebar.toggle("Fetch Live Yahoo Finance Data", value=False)
use_shrinkage = st.sidebar.toggle("Ledoit-Wolf Covariance Shrinkage", value=True)
rf_annual = st.sidebar.number_input("Risk-Free Rate (%)", 0.0, 10.0, 4.5, step=0.25) / 100.0
max_weight = st.sidebar.slider("Max Single-Asset Weight (%)", 15, 60, 35, step=5) / 100.0
capital = st.sidebar.number_input("Portfolio Capital ($)", 10_000, 10_000_000, 100_000, step=10_000)

prices_all, data_source = load_prices(tuple(selected_tickers), n_years, use_live)
st.sidebar.caption(f"Data Source: **{data_source}** ({len(prices_all)} trading days)")

asset_prices = prices_all[selected_tickers]
bench_prices = prices_all[BENCHMARK_TICKER]
asset_rets = compute_returns(asset_prices)
bench_rets = compute_returns(bench_prices.to_frame())[BENCHMARK_TICKER]

cov_ann = estimate_covariance(asset_rets, use_shrinkage=use_shrinkage)
mu_ann = estimate_expected_returns(asset_rets)

# Precompute core portfolios
w_eq = optimize_equal_weight(selected_tickers)
w_minv = optimize_min_variance(cov_ann, max_weight=max_weight)
w_sharpe = optimize_max_sharpe(mu_ann, cov_ann, rf=rf_annual, max_weight=max_weight)
w_erc = optimize_risk_parity(cov_ann, max_weight=max_weight)
w_hrp = optimize_hrp(asset_rets, cov=cov_ann)

tabs = st.tabs(
    [
        "1. Portfolio Optimizer & Frontier",
        "2. Walk-Forward Backtest Lab",
        "3. Institutional Risk & Stress",
        "4. Multi-Factor Attribution",
        "5. ML Alpha & GMM Regimes",
        "6. Correlated Monte Carlo",
    ]
)

# ============================================================================
# TAB 1: PORTFOLIO OPTIMIZER & EFFICIENT FRONTIER
# ============================================================================
with tabs[0]:
    st.subheader("Multi-Strategy Allocation Engine & Black-Litterman Views")

    with st.expander("Configure Black-Litterman Investor Views (Optional)"):
        bl_c1, bl_c2, bl_c3 = st.columns(3)
        view_ticker_1 = bl_c1.selectbox("View Asset 1", selected_tickers, index=0)
        view_ret_1 = bl_c2.slider("Expected Annual Return 1 (%)", -10.0, 35.0, 18.0, 1.0) / 100.0
        bl_conf = bl_c3.slider("View Confidence", 0.15, 0.95, 0.65, 0.05)

        bl_c4, bl_c5 = st.columns(2)
        view_ticker_2 = bl_c4.selectbox(
            "View Asset 2", selected_tickers, index=min(2, len(selected_tickers) - 1)
        )
        view_ret_2 = bl_c5.slider("Expected Annual Return 2 (%)", -10.0, 35.0, 22.0, 1.0) / 100.0

    bl_views = {view_ticker_1: view_ret_1, view_ticker_2: view_ret_2}
    w_bl, pi_prior, mu_post = optimize_black_litterman(
        cov_ann,
        views=bl_views,
        view_confidence=bl_conf,
        rf=rf_annual,
        max_weight=max_weight,
    )

    strategy_weights = {
        "Equal Weight (1/N)": w_eq,
        "Min Variance": w_minv,
        "Max Sharpe (Markowitz)": w_sharpe,
        "Risk Parity (ERC)": w_erc,
        "Hierarchical Risk Parity (HRP)": w_hrp,
        "Black-Litterman": w_bl,
    }

    active_strategy = st.selectbox(
        "Active Portfolio for Risk, Factor & Monte Carlo Tabs",
        list(strategy_weights.keys()),
        index=4,  # Default to HRP
    )
    active_w = strategy_weights[active_strategy]
    active_port_rets = asset_rets @ active_w

    # Summary comparison of all 6 strategies
    comp_rows = []
    for name, w in strategy_weights.items():
        ret_p = float(w @ mu_ann)
        vol_p = float(np.sqrt(w.to_numpy() @ cov_ann.to_numpy() @ w.to_numpy()))
        sr = (ret_p - rf_annual) / max(vol_p, 1e-12)
        hhi = float(np.sum(w.to_numpy() ** 2))
        eff_n = 1.0 / max(hhi, 1e-12)
        comp_rows.append(
            {
                "Strategy": name,
                "Expected Return (%)": round(ret_p * 100, 2),
                "Expected Volatility (%)": round(vol_p * 100, 2),
                "Ex-Ante Sharpe": round(sr, 2),
                "Effective N (1/HHI)": round(eff_n, 2),
                "Max Weight (%)": round(float(w.max()) * 100, 1),
            }
        )
    comp_df = pd.DataFrame(comp_rows)
    st.dataframe(comp_df, use_container_width=True, hide_index=True)

    col_ef, col_w = st.columns([1.2, 1.0])
    with col_ef:
        ef_df = compute_efficient_frontier(mu_ann, cov_ann, max_weight=max(max_weight, 0.45))
        fig_ef = go.Figure()
        if not ef_df.empty:
            fig_ef.add_trace(
                go.Scatter(
                    x=ef_df["Volatility (%)"],
                    y=ef_df["Expected Return (%)"],
                    mode="lines",
                    name="Efficient Frontier",
                    line=dict(color="#2563eb", width=3),
                )
            )
        fig_ef.add_trace(
            go.Scatter(
                x=comp_df["Expected Volatility (%)"],
                y=comp_df["Expected Return (%)"],
                mode="markers+text",
                text=comp_df["Strategy"].str.replace(" (Markowitz)", "", regex=False),
                textposition="top center",
                marker=dict(size=12, color="#dc2626"),
                name="Optimized Portfolios",
            )
        )
        fig_ef.update_layout(
            title="Markowitz Efficient Frontier & Strategy Positioning",
            xaxis_title="Annualized Volatility (%)",
            yaxis_title="Annualized Expected Return (%)",
            height=430,
        )
        st.plotly_chart(fig_ef, use_container_width=True)

    with col_w:
        w_df = pd.DataFrame(
            {name: (w * 100).round(2) for name, w in strategy_weights.items()}
        )
        w_melt = w_df.reset_index().melt(id_vars="index", var_name="Strategy", value_name="Weight (%)")
        fig_w = px.bar(
            w_melt,
            x="index",
            y="Weight (%)",
            color="Strategy",
            barmode="group",
            title="Allocation Comparison Across Optimization Engines",
            labels={"index": "Asset"},
            height=430,
        )
        st.plotly_chart(fig_w, use_container_width=True)

    st.subheader(f"Euler Risk Contribution Decomposition — {active_strategy}")
    rc_df = compute_risk_contributions(active_w, cov_ann)
    c_rc1, c_rc2 = st.columns([1.1, 1.0])
    c_rc1.dataframe(rc_df, use_container_width=True, hide_index=True)
    fig_rc = px.bar(
        rc_df.melt(id_vars="Ticker", value_vars=["Weight (%)", "Risk Share (%)"]),
        x="Ticker",
        y="value",
        color="variable",
        barmode="group",
        title="Capital Weight vs. True Volatility Risk Share (%)",
        labels={"value": "Percentage (%)", "variable": "Metric"},
    )
    c_rc2.plotly_chart(fig_rc, use_container_width=True)

# ============================================================================
# TAB 2: WALK-FORWARD BACKTEST LAB
# ============================================================================
with tabs[1]:
    st.subheader("Out-of-Sample Walk-Forward Backtester (With Rebalancing & Transaction Costs)")
    b1, b2, b3 = st.columns(3)
    rebal_freq = b1.selectbox("Rebalancing Frequency", ["M (Monthly)", "Q (Quarterly)"])
    lookback = b2.slider("Estimation Lookback Window (Trading Days)", 63, 252, 126, step=21)
    tx_bps = b3.slider("Transaction Cost + Slippage (bps)", 0, 50, 10, step=5)

    bt = run_walk_forward_backtest(
        asset_returns=asset_rets,
        benchmark_returns=bench_rets,
        rebalance_freq=rebal_freq[0],
        lookback_days=lookback,
        tx_cost_bps=float(tx_bps),
        max_weight=max_weight,
        rf_annual=rf_annual,
    )

    st.dataframe(bt.leaderboard, use_container_width=True, hide_index=True)

    fig_eq = px.line(
        bt.equity_curves,
        title="Out-of-Sample Equity Curves (Indexed to 100, Net of Transaction Costs)",
        labels={"value": "Portfolio Index (Base = 100)", "index": "Date", "variable": "Strategy"},
        height=420,
    )
    st.plotly_chart(fig_eq, use_container_width=True)

    fig_dd = px.area(
        bt.drawdowns,
        title="Underwater Drawdown Comparison (%)",
        labels={"value": "Drawdown (%)", "index": "Date", "variable": "Strategy"},
        height=320,
    )
    st.plotly_chart(fig_dd, use_container_width=True)

    st.download_button(
        "Download Backtest Leaderboard (CSV)",
        data=bt.leaderboard.to_csv(index=False),
        file_name="quantforge_backtest_leaderboard.csv",
        mime="text/csv",
    )

# ============================================================================
# TAB 3: INSTITUTIONAL RISK & STRESS TESTING
# ============================================================================
with tabs[2]:
    st.subheader(f"Institutional Risk Diagnostics — {active_strategy}")
    rm = compute_risk_metrics(active_port_rets, bench_rets, rf_annual=rf_annual)

    r1, r2, r3, r4, r5 = st.columns(5)
    r1.metric("CAGR", f"{rm.cagr * 100:.2f}%")
    r2.metric("Sharpe / Sortino", f"{rm.sharpe_ratio:.2f} / {rm.sortino_ratio:.2f}")
    r3.metric("Max Drawdown", f"{rm.max_drawdown * 100:.2f}%")
    r4.metric("Daily CVaR (95%)", f"{rm.cvar_95 * 100:.2f}%")
    r5.metric("Cornish-Fisher VaR", f"{rm.cf_var_95 * 100:.2f}%")

    r6, r7, r8, r9, r10 = st.columns(5)
    r6.metric("Calmar Ratio", f"{rm.calmar_ratio:.2f}")
    r7.metric("Omega Ratio", f"{rm.omega_ratio:.2f}")
    r8.metric("Ulcer Index", f"{rm.ulcer_index:.2f}")
    r9.metric("Beta vs SPY", f"{rm.beta:.2f}")
    r10.metric("Information Ratio", f"{rm.information_ratio:.2f}")

    col_corr, col_stress = st.columns(2)
    with col_corr:
        corr_mat = asset_rets.corr().round(2)
        fig_corr = px.imshow(
            corr_mat,
            text_auto=True,
            color_continuous_scale="RdBu_r",
            zmin=-1,
            zmax=1,
            title="Cross-Asset Return Correlation Matrix",
        )
        st.plotly_chart(fig_corr, use_container_width=True)

    with col_stress:
        st.markdown("#### Historical Macro Stress Tests")
        stress_df = run_stress_tests(active_w, portfolio_value=float(capital))
        st.dataframe(stress_df, use_container_width=True, hide_index=True)

        var_comp = pd.DataFrame(
            {
                "Metric": [
                    "Parametric VaR (95%)",
                    "Historical VaR (95%)",
                    "Cornish-Fisher VaR (95%)",
                    "Expected Shortfall / CVaR (95%)",
                    "Expected Shortfall / CVaR (99%)",
                ],
                "Daily Loss (%)": [
                    round(rm.param_var_95 * 100, 2),
                    round(rm.hist_var_95 * 100, 2),
                    round(rm.cf_var_95 * 100, 2),
                    round(rm.cvar_95 * 100, 2),
                    round(rm.cvar_99 * 100, 2),
                ],
            }
        )
        fig_var = px.bar(
            var_comp,
            x="Metric",
            y="Daily Loss (%)",
            color="Metric",
            title="Tail-Risk Comparison (Gaussian vs. Fat-Tail Adjusted)",
        )
        fig_var.update_layout(showlegend=False)
        st.plotly_chart(fig_var, use_container_width=True)

    roll_df = compute_rolling_metrics(active_port_rets, bench_rets, window=63, rf_annual=rf_annual)
    fig_roll = px.line(
        roll_df,
        title="63-Day Rolling Volatility, Sharpe Ratio & Market Beta",
        labels={"value": "Metric Value", "index": "Date"},
        height=340,
    )
    st.plotly_chart(fig_roll, use_container_width=True)

# ============================================================================
# TAB 4: MULTI-FACTOR ATTRIBUTION (OLS)
# ============================================================================
with tabs[3]:
    st.subheader(f"Multi-Factor Risk & Alpha Attribution — {active_strategy}")
    fa = run_factor_regression(active_port_rets, asset_rets, bench_rets, rf_annual=rf_annual)

    f1, f2, f3, f4 = st.columns(4)
    f1.metric("Annualized Jensen's Alpha", f"{fa.alpha_annual_pct:+.2f}%")
    f2.metric("Alpha t-Statistic", f"{fa.alpha_t_stat:.2f}")
    f3.metric("Model R²", f"{fa.r_squared:.3f}")
    f4.metric("Systematic Risk Share", f"{fa.systematic_var_share_pct:.1f}%")

    c_fa1, c_fa2 = st.columns([1.4, 1.0])
    c_fa1.dataframe(fa.factor_table, use_container_width=True, hide_index=True)

    var_decomp = pd.DataFrame(
        {
            "Source": ["Systematic (Factor-Driven)", "Idiosyncratic (Asset-Specific)"],
            "Variance Share (%)": [
                fa.systematic_var_share_pct,
                fa.idiosyncratic_var_share_pct,
            ],
        }
    )
    fig_pie = px.pie(
        var_decomp,
        names="Source",
        values="Variance Share (%)",
        hole=0.45,
        title="Portfolio Variance Decomposition",
    )
    c_fa2.plotly_chart(fig_pie, use_container_width=True)

# ============================================================================
# TAB 5: ML ALPHA & VOLATILITY REGIME LAB
# ============================================================================
with tabs[4]:
    st.subheader("Walk-Forward ML Return Forecasting & Unsupervised Volatility Regimes")
    with st.spinner("Running walk-forward TimeSeriesSplit ML evaluation & GMM regime clustering..."):
        ml_report = train_and_evaluate_alpha_models(asset_prices, bench_prices, horizon_days=21)
        regime_res = detect_volatility_regimes(bench_prices)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Best ML Model", ml_report.best_model_name)
    m2.metric("Walk-Forward Rank IC", f"{ml_report.rank_ic:.4f}")
    m3.metric("Directional Hit Rate", f"{ml_report.hit_rate_pct:.1f}%")
    m4.metric("Detected Market Regime", regime_res.current_regime)

    col_ml1, col_ml2 = st.columns(2)
    with col_ml1:
        st.markdown("#### Walk-Forward Model Comparison (4-Fold TimeSeriesSplit)")
        st.dataframe(ml_report.model_comparison, use_container_width=True, hide_index=True)

        pred_df = ml_report.latest_predictions.reset_index()
        pred_df.columns = ["Ticker", "Predicted Annualized Excess Return"]
        pred_df["Predicted Annualized Excess Return (%)"] = (
            pred_df["Predicted Annualized Excess Return"] * 100
        ).round(2)
        fig_pred = px.bar(
            pred_df,
            x="Ticker",
            y="Predicted Annualized Excess Return (%)",
            color="Predicted Annualized Excess Return (%)",
            color_continuous_scale="RdYlGn",
            title=f"Forward Alpha Forecast ({ml_report.best_model_name})",
        )
        st.plotly_chart(fig_pred, use_container_width=True)

    with col_ml2:
        fig_fi = px.bar(
            ml_report.feature_importances,
            x="Importance (%)",
            y="Feature",
            orientation="h",
            title="Alpha Feature Importances (%)",
        )
        fig_fi.update_layout(yaxis=dict(autorange="reversed"))
        st.plotly_chart(fig_fi, use_container_width=True)

    st.markdown("#### Unsupervised 3-State Gaussian Mixture Model (GMM) Market Regimes")
    reg_df = regime_res.regime_df.reset_index().rename(columns={"index": "Date"})
    fig_reg = px.scatter(
        reg_df,
        x="Date",
        y="price",
        color="Regime",
        color_discrete_map={
            "Low-Vol Bull": "#16a34a",
            "Normal Regime": "#2563eb",
            "High-Vol Stress": "#dc2626",
        },
        title="Benchmark Price Colored by Detected Volatility Regime (GMM)",
        labels={"price": "Benchmark Price (SPY)"},
        height=380,
    )
    st.plotly_chart(fig_reg, use_container_width=True)
    st.dataframe(regime_res.regime_summary, use_container_width=True, hide_index=True)

# ============================================================================
# TAB 6: CORRELATED MONTE CARLO SIMULATOR
# ============================================================================
with tabs[5]:
    st.subheader(f"Correlated Multi-Asset Monte Carlo Wealth Simulator — {active_strategy}")
    mc1, mc2, mc3, mc4 = st.columns(4)
    mc_horizon = mc1.slider("Horizon (Years)", 1, 10, 3)
    mc_paths = mc2.slider("Simulation Paths", 250, 2000, 1000, step=250)
    mc_goal = mc3.slider("Target Wealth Multiple (x)", 1.1, 3.0, 1.35, step=0.05)
    mc_fat = mc4.toggle("Student-t Fat Tails (df=6)", value=True)

    mc = run_monte_carlo_simulation(
        weights=active_w,
        mu_annual=mu_ann,
        cov_annual=cov_ann,
        initial_capital=float(capital),
        horizon_years=mc_horizon,
        n_simulations=mc_paths,
        fat_tails=mc_fat,
        target_multiple=mc_goal,
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Median Terminal Wealth", f"${mc.median_terminal:,.0f}")
    k2.metric("5th Percentile (Bear)", f"${mc.p05_terminal:,.0f}")
    k3.metric("Terminal CVaR (95%)", f"${mc.terminal_cvar_95:,.0f}")
    k4.metric(f"Prob. of ≥ {mc_goal:.2f}x Goal", f"{mc.prob_goal_pct:.1f}%")

    c_mc1, c_mc2 = st.columns([1.3, 1.0])
    with c_mc1:
        fig_fan = px.line(
            mc.percentile_paths,
            x="Trading Day",
            y=["P05 (Bear)", "P25", "P50 (Median)", "P75", "P95 (Bull)"],
            title=f"Projected Portfolio Wealth Fan Chart ({mc_paths:,} Correlated Paths)",
            labels={"value": "Portfolio Value ($)", "variable": "Percentile"},
        )
        st.plotly_chart(fig_fan, use_container_width=True)

    with c_mc2:
        fig_hist = px.histogram(
            x=mc.terminal_values,
            nbins=45,
            title=f"Terminal Wealth Distribution (Loss Prob: {mc.prob_loss_pct:.1f}%)",
            labels={"x": "Terminal Portfolio Value ($)"},
        )
        fig_hist.add_vline(x=capital, line_dash="dash", line_color="red", annotation_text="Initial")
        st.plotly_chart(fig_hist, use_container_width=True)
