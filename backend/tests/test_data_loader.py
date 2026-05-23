import pandas as pd

from app.compute.data import load_market_data


def test_load_market_data_returns_expected_assets():
    data = load_market_data()
    assert isinstance(data.market_caps, pd.Series)
    assert isinstance(data.cov_matrix, pd.DataFrame)
    expected = {"GFI", "MAG7", "MSCI_EU", "MSCI_JP", "MSCI_CN", "SP493"}
    assert set(data.market_caps.index) == expected
    assert data.cov_matrix.shape == (6, 6)
    assert data.risk_factors == list(data.market_caps.index)
