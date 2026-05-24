import pytest
from pydantic import ValidationError

from app.schemas import AppState, Liability, Outputs, View


def test_view_validates_confidence_range():
    view = View(
        name="MAG rocks",
        picking={"MAG7": 1.0, "SP493": -1.0},
        expected_return=0.05,
        confidence=0.5,
    )
    assert view.confidence == 0.5

    with pytest.raises(ValidationError):
        View(name="bad", picking={}, expected_return=0.05, confidence=1.5)


def test_app_state_defaults():
    state = AppState(views=[], liabilities=[])
    assert state.allow_shorting is False
    assert state.tau == 0.01
    assert state.delta == 2.5
    assert state.target_volatility == 0.12


def test_outputs_round_trip():
    out = Outputs(
        mkt_returns={"MAG7": 0.05},
        bl_returns={"MAG7": 0.06},
        no_liability_weights={"MAG7": 0.4},
        recommended_weights={"MAG7": 0.3},
        metrics={
            "expected_return": 0.07,
            "expected_risk": 0.11,
            "shortfall_flag": "low",
        },
        no_liability_metrics={
            "expected_return": 0.07,
            "asset_volatility": 0.10,
            "net_volatility": 0.14,
        },
        recommended_metrics={
            "expected_return": 0.08,
            "asset_volatility": 0.11,
            "net_volatility": 0.11,
        },
        effective_target_volatility=0.12,
    )
    assert out.metrics.shortfall_flag == "low"
    assert out.no_liability_metrics.net_volatility == 0.14
    assert out.recommended_metrics.net_volatility == 0.11
    assert out.effective_target_volatility == 0.12


def test_confidence_boundary_values():
    # Both boundaries should be accepted
    View(name="v", picking={"MAG7": 1}, expected_return=0.05, confidence=0.0)
    View(name="v", picking={"MAG7": 1}, expected_return=0.05, confidence=1.0)


def test_idiosyncratic_vol_boundary():
    # 0.0 valid, negative rejected
    Liability(name="l", exposure=0.5, idiosyncratic_vol=0.0, factor_loadings={"GFI": 1})
    with pytest.raises(ValidationError):
        Liability(name="l", exposure=0.5, idiosyncratic_vol=-0.01, factor_loadings={"GFI": 1})


def test_liability_exposure_constraints():
    # Positive exposure (valid)
    Liability(name="l", exposure=0.5, idiosyncratic_vol=0.05, factor_loadings={"GFI": 1})
    Liability(name="l", exposure=1.0, idiosyncratic_vol=0.05, factor_loadings={"GFI": 1})
    # Negative exposure must be rejected
    with pytest.raises(ValidationError):
        Liability(name="l", exposure=-0.3, idiosyncratic_vol=0.05, factor_loadings={"GFI": 1})
    # Zero must be rejected (gt=0)
    with pytest.raises(ValidationError):
        Liability(name="l", exposure=0.0, idiosyncratic_vol=0.05, factor_loadings={"GFI": 1})
    # Above 1.0 must be rejected
    with pytest.raises(ValidationError):
        Liability(name="l", exposure=1.5, idiosyncratic_vol=0.05, factor_loadings={"GFI": 1})
    # Default kind is "liability"
    lia = Liability(name="l", exposure=0.5, idiosyncratic_vol=0.05, factor_loadings={"GFI": 1})
    assert lia.kind == "liability"
    # kind="asset" parses and survives round-trip
    asset = Liability(
        name="a", kind="asset", exposure=0.3, idiosyncratic_vol=0.05, factor_loadings={"GFI": 1}
    )
    assert asset.kind == "asset"
    import json
    data = json.loads(asset.model_dump_json())
    assert data["kind"] == "asset"


def test_tau_delta_must_be_positive():
    AppState(tau=0.05, delta=3.0)  # OK
    with pytest.raises(ValidationError):
        AppState(tau=0.0)
    with pytest.raises(ValidationError):
        AppState(delta=0.0)
    with pytest.raises(ValidationError):
        AppState(tau=-0.01)
