from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
folder = "global"

market_caps = pd.read_pickle(DATA_DIR / folder / "market_caps.pkl")
cov_matrix = pd.read_pickle(DATA_DIR / folder / "cov_matrix.pkl")
corr_matrix = pd.read_pickle(DATA_DIR / folder / "corr_matrix.pkl")
risk_factors = list(market_caps.index)
