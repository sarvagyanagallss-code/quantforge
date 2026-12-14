from dataclasses import dataclass
from typing import Dict, List
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import TRADING_DAYS_PER_YEAR


@dataclass
class MLAlphaReport:
    model_comparison: pd.DataFrame
    latest_predictions: pd.Series
    feature_importances: pd.DataFrame
    best_model_name: str
    rank_ic: float
    hit_rate_pct: float


@dataclass
class RegimeDetectionResult:
    regime_df: pd.DataFrame
    regime_summary: pd.DataFrame
    current_regime: str


def _compute_rsi(series: pd.Series, window: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0.0).rolling(window).mean()
    loss = (-delta.clip(upper=0.0)).rolling(window).mean()
    rs = gain / loss.replace(0.0, np.nan)
    return 100.0 - (100.0 / (1.0 + rs))


def engineer_panel_features(
    prices: pd.DataFrame,
    benchmark_prices: pd.Series,
    horizon_days: int = 21,
) -> pd.DataFrame:
    """
    Build a cross-sectional panel dataset (date x ticker) of technical &
    statistical alpha features with forward `horizon_days` excess return targets.
    """
    rets = prices.pct_change()
    bench_ret = benchmark_prices.pct_change()
    bench_fwd = benchmark_prices.shift(-horizon_days) / benchmark_prices - 1.0

    frames: List[pd.DataFrame] = []
    for ticker in prices.columns:
        p = prices[ticker]
        r = rets[ticker]

        ma21 = p.rolling(21).mean()
        sd21 = p.rolling(21).std().replace(0.0, np.nan)
        vol10 = r.rolling(10).std()
        vol63 = r.rolling(63).std().replace(0.0, np.nan)
        high63 = p.rolling(63).max().replace(0.0, np.nan)

        roll_cov = r.rolling(63).cov(bench_ret)
        roll_var = bench_ret.rolling(63).var().replace(0.0, np.nan)
        beta63 = roll_cov / roll_var

        df_t = pd.DataFrame(
            {
                "date": prices.index,
                "ticker": ticker,
                "mom_5d": p.pct_change(5),
                "mom_21d": p.pct_change(21),
                "mom_63d": p.pct_change(63),
                "vol_21d": r.rolling(21).std() * np.sqrt(TRADING_DAYS_PER_YEAR),
                "vol_ratio_10_63": vol10 / vol63,
                "rsi_14": _compute_rsi(p, 14) / 100.0,
                "bollinger_z": (p - ma21) / sd21,
                "dist_high_63d": p / high63 - 1.0,
                "beta_63d": beta63,
                "fwd_excess_ret": (p.shift(-horizon_days) / p - 1.0) - bench_fwd,
            }
        )
        frames.append(df_t)

    panel = pd.concat(frames, ignore_index=True)
    return panel.sort_values(["date", "ticker"]).reset_index(drop=True)


FEATURE_COLUMNS = [
    "mom_5d",
    "mom_21d",
    "mom_63d",
    "vol_21d",
    "vol_ratio_10_63",
    "rsi_14",
    "bollinger_z",
    "dist_high_63d",
    "beta_63d",
]


def train_and_evaluate_alpha_models(
    prices: pd.DataFrame,
    benchmark_prices: pd.Series,
    horizon_days: int = 21,
) -> MLAlphaReport:
    """
    Evaluate Ridge, Random Forest, and Gradient Boosting using walk-forward
    TimeSeriesSplit cross-validation on 21-day forward excess returns.
    Computes Spearman Rank IC, directional Hit Rate, and RMSE.
    """
    panel = engineer_panel_features(prices, benchmark_prices, horizon_days=horizon_days)
    latest_date = panel["date"].max()
    latest_slice = panel[panel["date"] == latest_date].dropna(subset=FEATURE_COLUMNS)

    train_panel = panel.dropna(subset=FEATURE_COLUMNS + ["fwd_excess_ret"]).copy()
    # Sample every 5th trading day to reduce overlapping-label autocorrelation
    unique_dates = sorted(train_panel["date"].unique())
    sampled_dates = set(unique_dates[::5])
    train_panel = train_panel[train_panel["date"].isin(sampled_dates)].reset_index(drop=True)

    X = train_panel[FEATURE_COLUMNS].to_numpy(dtype=float)
    y = train_panel["fwd_excess_ret"].to_numpy(dtype=float)

    models = {
        "Ridge Regression": Pipeline(
            [("scaler", StandardScaler()), ("reg", Ridge(alpha=10.0))]
        ),
        "Random Forest": RandomForestRegressor(
            n_estimators=80, max_depth=5, min_samples_leaf=8, random_state=42, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=80, max_depth=3, learning_rate=0.05, random_state=42
        ),
    }

    tscv = TimeSeriesSplit(n_splits=4)
    rows = []
    fitted_models = {}

    for name, model in models.items():
        oof_preds = []
        oof_true = []
        for tr_idx, va_idx in tscv.split(X):
            model.fit(X[tr_idx], y[tr_idx])
            preds = model.predict(X[va_idx])
            oof_preds.append(preds)
            oof_true.append(y[va_idx])

        y_pred_all = np.concatenate(oof_preds)
        y_true_all = np.concatenate(oof_true)

        ic, _ = spearmanr(y_pred_all, y_true_all)
        ic = 0.0 if np.isnan(ic) else float(ic)
        hit_rate = float(np.mean(np.sign(y_pred_all) == np.sign(y_true_all)) * 100.0)
        rmse = float(np.sqrt(mean_squared_error(y_true_all, y_pred_all)) * 100.0)

        rows.append(
            {
                "Model": name,
                "Walk-Forward Rank IC": round(ic, 4),
                "Hit Rate (%)": round(hit_rate, 1),
                "RMSE (%)": round(rmse, 2),
            }
        )
        # Refit on full available training panel for forward inference
        model.fit(X, y)
        fitted_models[name] = model

    comp_df = pd.DataFrame(rows).sort_values("Walk-Forward Rank IC", ascending=False)
    best_name = str(comp_df.iloc[0]["Model"])
    best_model = fitted_models[best_name]

    # Forward annualized expected alpha forecast per ticker
    X_latest = latest_slice[FEATURE_COLUMNS].to_numpy(dtype=float)
    raw_pred = best_model.predict(X_latest)
    ann_factor = TRADING_DAYS_PER_YEAR / horizon_days
    latest_preds = pd.Series(
        np.clip(raw_pred * ann_factor, -0.35, 0.45),
        index=latest_slice["ticker"].values,
        name="ML Expected Annual Excess Return",
    ).sort_values(ascending=False)

    # Extract feature importances (tree importance or standardized absolute Ridge coefs)
    if best_name == "Ridge Regression":
        imp = np.abs(best_model.named_steps["reg"].coef_)
    else:
        imp = best_model.feature_importances_
    imp = imp / max(imp.sum(), 1e-12) * 100.0
    fi_df = pd.DataFrame(
        {"Feature": FEATURE_COLUMNS, "Importance (%)": np.round(imp, 1)}
    ).sort_values("Importance (%)", ascending=False)

    return MLAlphaReport(
        model_comparison=comp_df,
        latest_predictions=latest_preds,
        feature_importances=fi_df,
        best_model_name=best_name,
        rank_ic=float(comp_df.iloc[0]["Walk-Forward Rank IC"]),
        hit_rate_pct=float(comp_df.iloc[0]["Hit Rate (%)"]),
    )


def detect_volatility_regimes(benchmark_prices: pd.Series) -> RegimeDetectionResult:
    """
    Unsupervised 3-state Gaussian Mixture Model (GMM) classifying market regimes
    from rolling 21-day realized volatility, rolling return, and drawdown depth.
    """
    ret = benchmark_prices.pct_change()
    roll_vol = ret.rolling(21).std() * np.sqrt(TRADING_DAYS_PER_YEAR)
    roll_ret = ret.rolling(21).mean() * TRADING_DAYS_PER_YEAR
    dd = benchmark_prices / benchmark_prices.cummax() - 1.0

    feat = pd.DataFrame(
        {
            "price": benchmark_prices,
            "roll_vol": roll_vol,
            "roll_ret": roll_ret,
            "drawdown": dd,
        }
    ).dropna()

    X = StandardScaler().fit_transform(feat[["roll_vol", "roll_ret", "drawdown"]])
    gmm = GaussianMixture(n_components=3, covariance_type="full", random_state=42)
    raw_states = gmm.fit_predict(X)
    feat["raw_state"] = raw_states

    # Order states by mean volatility so labels are semantically consistent
    state_vol = feat.groupby("raw_state")["roll_vol"].mean().sort_values()
    label_map: Dict[int, str] = {
        int(state_vol.index[0]): "Low-Vol Bull",
        int(state_vol.index[1]): "Normal Regime",
        int(state_vol.index[2]): "High-Vol Stress",
    }
    feat["Regime"] = feat["raw_state"].map(label_map)

    summary = (
        feat.groupby("Regime", as_index=False)
        .agg(
            Days=("price", "count"),
            Avg_Annual_Vol_Pct=("roll_vol", lambda s: round(s.mean() * 100, 1)),
            Avg_Annual_Ret_Pct=("roll_ret", lambda s: round(s.mean() * 100, 1)),
            Avg_Drawdown_Pct=("drawdown", lambda s: round(s.mean() * 100, 1)),
        )
    )
    summary["Share (%)"] = (summary["Days"] / len(feat) * 100).round(1)

    return RegimeDetectionResult(
        regime_df=feat,
        regime_summary=summary,
        current_regime=str(feat["Regime"].iloc[-1]),
    )
