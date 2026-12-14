# QuantForge — Quantitative Portfolio Optimization, Risk & ML Backtesting Engine

An end-to-end **Quantitative Finance & Machine Learning** research platform implementing institutional portfolio construction, tail-risk analytics, multi-factor regression attribution, walk-forward ML alpha forecasting, unsupervised volatility regime detection, and correlated Monte Carlo simulation.

## Architecture

```text
quantforge/
├── app.py                   # 6-tab Streamlit + Plotly institutional quant terminal
├── src/
│   ├── config.py            # Multi-asset universe, benchmark & macro stress scenarios
│   ├── market_data.py       # Live Yahoo Finance loader + 3-state Markov regime simulator
│   ├── optimizer.py         # Ledoit-Wolf, Markowitz, ERC Risk Parity, HRP & Black-Litterman
│   ├── risk_engine.py       # Parametric/Historical/Cornish-Fisher VaR, CVaR, Euler RC & Stress
│   ├── factor_model.py      # OLS multi-factor attribution & systematic/idiosyncratic split
│   ├── ml_alpha.py          # Walk-forward TimeSeriesSplit ML alpha + 3-state GMM regimes
│   ├── backtester.py        # Out-of-sample periodic rebalancing engine with bps tx costs
│   └── monte_carlo.py       # Cholesky-correlated Gaussian & Student-t fat-tail wealth paths
├── tests/
│   └── test_quantforge.py   # Pytest verification across all 6 quantitative engines
├── Dockerfile               # Python 3.12-slim production container
└── requirements.txt
```

## Quantitative Methods Implemented

1. **Portfolio Optimization (`src/optimizer.py`)**
   - **Ledoit-Wolf Shrinkage Covariance** to mitigate sample covariance estimation error.
   - **Markowitz Max-Sharpe & Minimum Variance** (constrained SLSQP quadratic programming).
   - **Equal Risk Contribution / Risk Parity (ERC)** equalizing marginal volatility contributions.
   - **Hierarchical Risk Parity (HRP)** following López de Prado (2016): correlation distance $d_{ij} = \sqrt{\frac{1}{2}(1-\rho_{ij})}$, Ward linkage clustering, quasi-diagonalization, and recursive bisection.
   - **Black-Litterman Model** blending market-cap equilibrium priors ($\Pi = \delta \Sigma w_{\text{mkt}}$) with confidence-weighted investor views.

2. **Institutional Risk & Stress Testing (`src/risk_engine.py`)**
   - **Parametric, Historical, and Cornish-Fisher (skew/kurtosis-adjusted) VaR** plus **Expected Shortfall (CVaR)** at 95% and 99%.
   - **Euler Risk Contribution Decomposition** comparing capital weight vs. volatility risk share.
   - **Drawdown & Ratio Suite:** Sharpe, Sortino, Calmar, Omega, Ulcer Index, Tracking Error, Information Ratio, Rolling Beta, and 4 macro stress tests (2008 GFC, 2020 COVID, 2022 Rate Hike, AI Contraction).

3. **Multi-Factor Attribution (`src/factor_model.py`)**
   - OLS regression of excess returns against Market (`MKT_RF`), Cross-Sectional Momentum (`MOM`), and Low-Volatility (`LOW_VOL`) factors with t-statistics, p-values, annualized Jensen's Alpha, and Systematic vs. Idiosyncratic variance decomposition.

4. **Walk-Forward ML Alpha & Volatility Regimes (`src/ml_alpha.py`)**
   - Engineers 9 technical/cross-sectional alpha signals (5d/21d/63d momentum, realized vol, vol ratio, RSI-14, Bollinger z-score, 63d high distance, rolling beta) and evaluates **Ridge**, **Random Forest**, and **Gradient Boosting** via 4-fold `TimeSeriesSplit` using **Spearman Rank IC** and **Directional Hit Rate**.
   - Fits a 3-state **Gaussian Mixture Model (GMM)** to detect *Low-Vol Bull*, *Normal*, and *High-Vol Stress* market regimes.

5. **Out-of-Sample Walk-Forward Backtester & Monte Carlo (`src/backtester.py`, `src/monte_carlo.py`)**
   - Simulates Monthly/Quarterly rebalancing across all strategies with weight drift, turnover tracking, and basis-point transaction costs.
   - Runs Cholesky-correlated **Student-t (df=6)** and Gaussian Monte Carlo simulations for terminal wealth percentiles, loss probability, goal probability, and Terminal CVaR.

## Run Locally & Test

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# Run unit tests
pytest -v

# Launch terminal
streamlit run app.py
```

## Run with Docker

```bash
docker build -t quantforge .
docker run -p 8501:8501 quantforge
```
