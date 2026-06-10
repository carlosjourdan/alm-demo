from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent.parent.parent / "data"


@dataclass(frozen=True)
class MarketData:
    market_caps: pd.Series
    cov_matrix: pd.DataFrame
    corr_matrix: pd.DataFrame
    risk_factors: list[str]


@lru_cache(maxsize=1)
def load_market_data(folder: str = "global") -> MarketData:
    base = DATA_DIR / folder
    market_caps = pd.read_pickle(base / "market_caps.pkl")
    cov_matrix = pd.read_pickle(base / "cov_matrix.pkl")
    corr_matrix = pd.read_pickle(base / "corr_matrix.pkl")
    return MarketData(
        market_caps=market_caps,
        cov_matrix=cov_matrix,
        corr_matrix=corr_matrix,
        risk_factors=list(market_caps.index),
    )
