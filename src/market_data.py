from typing import List, Tuple
import numpy as np
import pandas as pd

from src.config import ASSET_UNIVERSE, BENCHMARK_TICKER, TRADING_DAYS_PER_YEAR


def _build_correlation_matrix(tickers: List[str]) -> np.ndarray:
    """
    Construct a positive-definite realistic cross-asset correlation matrix:
    - Same-sector equities: ~0.68
    - Cross-sector equities: ~0.48
    - Equities vs Emerging Markets: ~0.42
    - Equities vs Sovereign Bonds (TLT): -0.25 (flight-to-quality)
    - Equities vs Gold (GLD): ~0.06
    """
    n = len(tickers)
    corr = np.eye(n, dtype=float)
    for i in range(n):
        for j in range(i + 1, n):
            a = ASSET_UNIVERSE[tickers[i]]
            b = ASSET_UNIVERSE[tickers[j]]
            if a.asset_class == "Fixed Income" or b.asset_class == "Fixed Income":
                if a.asset_class == "Commodity" or b.asset_class == "Commodity":
                    rho = 0.18
                else:
                    rho = -0.25
            elif a.asset_class == "Commodity" or b.asset_class == "Commodity":
                rho = 0.07
            elif a.sector == b.sector:
                rho = 0.70
            elif a.asset_class == "International" or b.asset_class == "International":
                rho = 0.44
            else:
                rho = 0.50
            corr[i, j] = corr[j, i] = rho

    # Ensure strict positive definiteness via eigenvalue floor
    eigvals, eigvecs = np.linalg.eigh(corr)
    eigvals = np.maximum(eigvals, 1e-4)
    corr_pd = eigvecs @ np.diag(eigvals) @ eigvecs.T
    d = np.sqrt(np.diag(corr_pd))
    return corr_pd / np.outer(d, d)


def simulate_regime_market_data(
    tickers: List[str],
    n_years: int = 5,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Generate realistic correlated multi-asset daily prices using a 3-state
    Markov regime-switching stochastic volatility process (Bull / Normal / Stress)
    with Cholesky-correlated fat-tailed innovations.
    """
    rng = np.random.default_rng(seed)
    all_tickers = list(dict.fromkeys(tickers + [BENCHMARK_TICKER]))
    n_days = n_years * TRADING_DAYS_PER_YEAR
    dates = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=n_days)

    # 3-state Markov transition matrix: 0=Bull (low vol), 1=Normal, 2=Stress (high vol)
    trans_mat = np.array(
        [
            [0.985, 0.013, 0.002],
            [0.018, 0.972, 0.010],
            [0.005, 0.040, 0.955],
        ]
    )
    vol_mult = [0.75, 1.00, 1.85]
    drift_shift = [0.04, 0.00, -0.22]

    regimes = np.zeros(n_days, dtype=int)
    regimes[0] = 1
    for t in range(1, n_days):
        regimes[t] = rng.choice(3, p=trans_mat[regimes[t - 1]])

    corr = _build_correlation_matrix(all_tickers)
    chol = np.linalg.cholesky(corr)

    # Student-t (df=7) innovations for realistic kurtosis / fat tails
    raw_t = rng.standard_t(df=7, size=(n_days, len(all_tickers))) / np.sqrt(7 / 5)
    correlated_z = raw_t @ chol.T

    dt = 1.0 / TRADING_DAYS_PER_YEAR
    prices = np.zeros((n_days, len(all_tickers)), dtype=float)
    prices[0] = 100.0

    for idx, ticker in enumerate(all_tickers):
        meta = ASSET_UNIVERSE[ticker]
        for t in range(1, n_days):
            r_state = regimes[t]
            # Bonds & Gold get mild flight-to-safety boost during equity stress
            if meta.asset_class in ("Fixed Income", "Commodity") and r_state == 2:
                mu = meta.base_drift + 0.06
                sigma = meta.base_vol * 1.15
            else:
                mu = meta.base_drift + drift_shift[r_state] * max(meta.market_beta, 0.4)
                sigma = meta.base_vol * vol_mult[r_state]

            log_ret = (mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * correlated_z[t, idx]
            prices[t, idx] = prices[t - 1, idx] * np.exp(log_ret)

    price_df = pd.DataFrame(prices, index=dates, columns=all_tickers)
    regime_series = pd.Series(regimes, index=dates, name="true_regime")
    return price_df, regime_series


def fetch_market_data(
    tickers: List[str],
    n_years: int = 5,
    use_live_data: bool = False,
    seed: int = 42,
) -> Tuple[pd.DataFrame, str]:
    """
    Load daily adjusted close prices either live via yfinance (with automatic
    fallback) or from the regime-switching stochastic simulator.
    """
    all_tickers = list(dict.fromkeys(tickers + [BENCHMARK_TICKER]))
    if use_live_data:
        try:
            import yfinance as yf

            end = pd.Timestamp.today()
            start = end - pd.DateOffset(years=n_years)
            raw = yf.download(
                all_tickers,
                start=start.strftime("%Y-%m-%d"),
                end=end.strftime("%Y-%m-%d"),
                auto_adjust=True,
                progress=False,
            )
            close = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw
            close = close.dropna(how="all").ffill().dropna()
            if len(close) >= 120 and all(t in close.columns for t in all_tickers):
                return close[all_tickers], "Live Yahoo Finance"
        except Exception:
            pass

    sim_prices, _ = simulate_regime_market_data(tickers, n_years=n_years, seed=seed)
    return sim_prices, "Simulated Multi-Regime Market (Offline-Safe)"


def compute_returns(prices: pd.DataFrame, log_returns: bool = False) -> pd.DataFrame:
    if log_returns:
        return np.log(prices / prices.shift(1)).dropna()
    return prices.pct_change().dropna()
