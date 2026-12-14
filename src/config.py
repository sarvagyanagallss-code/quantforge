from dataclasses import dataclass
from typing import Dict, List

TRADING_DAYS_PER_YEAR = 252
DEFAULT_RISK_FREE_RATE = 0.045  # 4.5% annualized risk-free benchmark


@dataclass(frozen=True)
class AssetMeta:
    ticker: str
    name: str
    asset_class: str
    sector: str
    base_drift: float
    base_vol: float
    market_beta: float
    market_cap_weight: float


# Multi-asset institutional universe (US Tech/Equities, India ETF, Bonds, Gold, Semis)
ASSET_UNIVERSE: Dict[str, AssetMeta] = {
    "AAPL": AssetMeta("AAPL", "Apple Inc.", "Equity", "Technology", 0.145, 0.24, 1.15, 0.16),
    "MSFT": AssetMeta("MSFT", "Microsoft Corp.", "Equity", "Technology", 0.155, 0.23, 1.10, 0.16),
    "NVDA": AssetMeta("NVDA", "NVIDIA Corp.", "Equity", "Semiconductors", 0.240, 0.42, 1.55, 0.12),
    "JPM": AssetMeta("JPM", "JPMorgan Chase", "Equity", "Financials", 0.115, 0.22, 1.05, 0.10),
    "JNJ": AssetMeta("JNJ", "Johnson & Johnson", "Equity", "Healthcare", 0.080, 0.16, 0.65, 0.08),
    "XOM": AssetMeta("XOM", "Exxon Mobil", "Equity", "Energy", 0.095, 0.25, 0.85, 0.07),
    "INDA": AssetMeta("INDA", "iShares MSCI India ETF", "International", "Emerging Markets", 0.125, 0.21, 0.80, 0.08),
    "TLT": AssetMeta("TLT", "20+ Year Treasury Bond ETF", "Fixed Income", "Sovereign Bonds", 0.045, 0.14, -0.22, 0.10),
    "GLD": AssetMeta("GLD", "SPDR Gold Shares", "Commodity", "Precious Metals", 0.075, 0.15, 0.08, 0.07),
    "SPY": AssetMeta("SPY", "S&P 500 ETF (Benchmark)", "Index", "Broad Market", 0.105, 0.165, 1.00, 0.06),
}

DEFAULT_TICKERS: List[str] = ["AAPL", "MSFT", "NVDA", "JPM", "JNJ", "INDA", "TLT", "GLD"]
BENCHMARK_TICKER = "SPY"

# Institutional historical stress-test shock definitions (cumulative asset-class shocks)
STRESS_SCENARIOS: Dict[str, Dict[str, float]] = {
    "2008 Global Financial Crisis": {
        "Technology": -0.42,
        "Semiconductors": -0.48,
        "Financials": -0.62,
        "Healthcare": -0.22,
        "Energy": -0.38,
        "Emerging Markets": -0.52,
        "Sovereign Bonds": 0.21,
        "Precious Metals": 0.05,
        "Broad Market": -0.46,
    },
    "2020 COVID-19 Liquidity Shock": {
        "Technology": -0.24,
        "Semiconductors": -0.28,
        "Financials": -0.36,
        "Healthcare": -0.18,
        "Energy": -0.52,
        "Emerging Markets": -0.34,
        "Sovereign Bonds": 0.14,
        "Precious Metals": -0.04,
        "Broad Market": -0.32,
    },
    "2022 Rate-Hike & Inflation Selloff": {
        "Technology": -0.31,
        "Semiconductors": -0.38,
        "Financials": -0.14,
        "Healthcare": -0.05,
        "Energy": 0.34,
        "Emerging Markets": -0.18,
        "Sovereign Bonds": -0.29,
        "Precious Metals": -0.02,
        "Broad Market": -0.19,
    },
    "AI & Growth Valuation Contraction": {
        "Technology": -0.28,
        "Semiconductors": -0.40,
        "Financials": -0.06,
        "Healthcare": 0.04,
        "Energy": 0.05,
        "Emerging Markets": -0.10,
        "Sovereign Bonds": 0.07,
        "Precious Metals": 0.08,
        "Broad Market": -0.16,
    },
}
