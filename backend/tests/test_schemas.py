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
    )
    assert out.metrics.shortfall_flag == "low"
