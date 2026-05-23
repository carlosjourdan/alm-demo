import math

from app.compute.alm import compute_alm
from app.compute.bl import compute_bl
from app.compute.data import load_market_data
from app.schemas import AppState, Liability


def test_compute_alm_no_liabilities_returns_max_sharpe():
    market = load_market_data()
    state = AppState()
    bl = compute_bl(state, market)
    result = compute_alm(state, market, bl)

    total = sum(result.no_liability_weights.values())
    assert math.isclose(total, 1.0, abs_tol=1e-4)

    assert result.recommended_weights == result.no_liability_weights


def test_compute_alm_with_liability_pins_exposure():
    market = load_market_data()
    state = AppState(
        liabilities=[
            Liability(
                name="duration_long",
                exposure=0.3,
                idiosyncratic_vol=0.05,
                factor_loadings={
                    "MAG7": 0.0,
                    "SP493": 0.2,
                    "MSCI_EU": 0.0,
                    "MSCI_JP": 0.0,
                    "MSCI_CN": 0.0,
                    "GFI": 0.5,
                },
            )
        ]
    )
    bl = compute_bl(state, market)
    result = compute_alm(state, market, bl)

    assert math.isclose(result.recommended_weights["duration_long"], 0.3, abs_tol=1e-4)

    standard_sum = sum(
        w for k, w in result.recommended_weights.items() if k != "duration_long"
    )
    assert math.isclose(standard_sum, 1.0, abs_tol=1e-4)
