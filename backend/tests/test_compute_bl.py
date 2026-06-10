import numpy as np

from app.compute.bl import compute_bl
from app.compute.data import load_market_data
from app.schemas import AppState, View


def test_compute_bl_no_views_matches_market_prior():
    market = load_market_data()
    state = AppState(views=[])
    result = compute_bl(state, market)

    np.testing.assert_allclose(
        list(result.bl_returns.values()),
        list(result.mkt_returns.values()),
        rtol=1e-9,
    )


def test_compute_bl_with_views_shifts_returns():
    market = load_market_data()
    state = AppState(
        views=[
            View(
                name="MAG rocks",
                picking={"MAG7": 1.0, "SP493": -1.0},
                expected_return=0.05,
                confidence=0.5,
            )
        ]
    )
    result = compute_bl(state, market)

    spread = result.bl_returns["MAG7"] - result.bl_returns["SP493"]
    prior_spread = result.mkt_returns["MAG7"] - result.mkt_returns["SP493"]
    assert spread > prior_spread, "View should widen MAG7-SP493 spread"


def test_compute_bl_returns_posterior_cov_larger_than_prior():
    market = load_market_data()
    state = AppState(
        views=[
            View(
                name="MAG rocks",
                picking={"MAG7": 1.0, "SP493": -1.0},
                expected_return=0.05,
                confidence=0.5,
            )
        ]
    )
    result = compute_bl(state, market)

    prior_var = market.cov_matrix.values.diagonal()
    posterior_var = result.bl_cov.values.diagonal()
    assert (posterior_var >= prior_var - 1e-12).all()
