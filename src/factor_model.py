from dataclasses import dataclass
from typing import Dict
import numpy as np
import pandas as pd
from scipy import stats

from src.config import DEFAULT_RISK_FREE_RATE, TRADING_DAYS_PER_YEAR


@dataclass
class FactorAttributionResult:
    alpha_annual_pct: float
    alpha_t_stat: float
    r_squared: float
    adj_r_squared: float
    systematic_var_share_pct: float
    idiosyncratic_var_share_pct: float
    factor_table: pd.DataFrame


def construct_factor_returns(
    asset_returns: pd.DataFrame,
    benchmark_returns: pd.Series,
    rf_annual: float = DEFAULT_RISK_FREE_RATE,
) -> pd.DataFrame:
    """
    Build transparent daily risk factors directly from the asset universe:
    - MKT_RF: Benchmark excess return over risk-free rate
    - MOM: Cross-sectional 63-day momentum long-short factor (top tercile minus bottom tercile)
    - LOW_VOL: Defensive low-volatility minus high-volatility spread
    - BOND_EQ: Macro duration / flight-to-quality spread (if TLT present, else min-beta minus max-beta)
    """
    rf_daily = rf_annual / TRADING_DAYS_PER_YEAR
    aligned_b = benchmark_returns.reindex(asset_returns.index).fillna(0.0)

    # 1. Market excess return
    mkt_rf = aligned_b - rf_daily

    # 2. Cross-sectional Momentum (past 63d cumulative return, lagged 1 day)
    roll_mom = asset_returns.rolling(63).sum().shift(1)
    mom_ret = pd.Series(0.0, index=asset_returns.index)
    # 3. Low-Volatility factor (past 42d realized vol, lagged 1 day)
    roll_vol = asset_returns.rolling(42).std().shift(1)
    low_vol_ret = pd.Series(0.0, index=asset_returns.index)

    n_assets = asset_returns.shape[1]
    k = max(1, n_assets // 3)

    for dt in asset_returns.index[65:]:
        m_row = roll_mom.loc[dt].dropna()
        v_row = roll_vol.loc[dt].dropna()
        r_row = asset_returns.loc[dt]
        if len(m_row) >= 2 * k:
            winners = m_row.nlargest(k).index
            losers = m_row.nsmallest(k).index
            mom_ret.loc[dt] = r_row[winners].mean() - r_row[losers].mean()
        if len(v_row) >= 2 * k:
            calm = v_row.nsmallest(k).index
            wild = v_row.nlargest(k).index
            low_vol_ret.loc[dt] = r_row[calm].mean() - r_row[wild].mean()

    factors = pd.DataFrame(
        {
            "MKT_RF": mkt_rf,
            "MOM": mom_ret,
            "LOW_VOL": low_vol_ret,
        },
        index=asset_returns.index,
    )
    return factors.iloc[65:].dropna()


def run_factor_regression(
    portfolio_returns: pd.Series,
    asset_returns: pd.DataFrame,
    benchmark_returns: pd.Series,
    rf_annual: float = DEFAULT_RISK_FREE_RATE,
) -> FactorAttributionResult:
    """
    OLS multi-factor regression:
      R_p - R_f = alpha + b_MKT * MKT_RF + b_MOM * MOM + b_LV * LOW_VOL + eps
    Computes t-stats, p-values, R^2, and Systematic vs. Idiosyncratic Risk Decomposition.
    """
    rf_daily = rf_annual / TRADING_DAYS_PER_YEAR
    factors = construct_factor_returns(asset_returns, benchmark_returns, rf_annual)
    y = (portfolio_returns.reindex(factors.index) - rf_daily).dropna()
    X_df = factors.reindex(y.index)

    n = len(y)
    k = X_df.shape[1]
    X = np.column_stack([np.ones(n), X_df.to_numpy(dtype=float)])
    y_arr = y.to_numpy(dtype=float)

    # OLS closed form with Moore-Penrose pseudoinverse for numerical stability
    beta_hat = np.linalg.pinv(X) @ y_arr
    y_hat = X @ beta_hat
    residuals = y_arr - y_hat

    dof = max(n - k - 1, 1)
    sigma2 = float((residuals @ residuals) / dof)
    cov_beta = sigma2 * np.linalg.pinv(X.T @ X)
    se = np.sqrt(np.maximum(np.diag(cov_beta), 1e-12))
    t_stats = beta_hat / se
    p_vals = 2.0 * (1.0 - stats.t.cdf(np.abs(t_stats), df=dof))

    ss_tot = float(np.sum((y_arr - y_arr.mean()) ** 2))
    ss_res = float(np.sum(residuals**2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
    adj_r2 = 1.0 - (1.0 - r2) * (n - 1) / dof

    var_total = float(np.var(y_arr, ddof=1))
    var_sys = float(np.var(y_hat, ddof=1))
    sys_share = np.clip(var_sys / max(var_total, 1e-12) * 100.0, 0.0, 100.0)
    idio_share = 100.0 - sys_share

    factor_names = ["Alpha (Daily)", "Market (MKT_RF)", "Momentum (MOM)", "Low Volatility (LOW_VOL)"]
    factor_table = pd.DataFrame(
        {
            "Factor": factor_names,
            "Loading / Estimate": np.round(beta_hat, 4),
            "Std Error": np.round(se, 4),
            "t-Statistic": np.round(t_stats, 2),
            "p-Value": np.round(p_vals, 4),
            "Significant (5%)": ["Yes" if p < 0.05 else "No" for p in p_vals],
        }
    )

    return FactorAttributionResult(
        alpha_annual_pct=round(float(beta_hat[0] * TRADING_DAYS_PER_YEAR * 100.0), 2),
        alpha_t_stat=round(float(t_stats[0]), 2),
        r_squared=round(float(r2), 3),
        adj_r_squared=round(float(adj_r2), 3),
        systematic_var_share_pct=round(float(sys_share), 1),
        idiosyncratic_var_share_pct=round(float(idio_share), 1),
        factor_table=factor_table,
    )
