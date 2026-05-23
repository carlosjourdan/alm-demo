from app.compute.pipeline import compute_outputs
from app.schemas import AppState, Liability, View


def test_pipeline_empty_state():
    outputs = compute_outputs(AppState())
    assert set(outputs.mkt_returns.keys()) == set(outputs.bl_returns.keys())
    assert outputs.metrics.shortfall_flag in {"low", "medium", "high"}
    assert outputs.recommended_weights == outputs.no_liability_weights


def test_pipeline_full_state():
    state = AppState(
        views=[
            View(
                name="MAG rocks",
                picking={"MAG7": 1.0, "SP493": -1.0},
                expected_return=0.05,
                confidence=0.5,
            )
        ],
        liabilities=[
            Liability(
                name="duration_long",
                exposure=0.3,
                idiosyncratic_vol=0.05,
                factor_loadings={"GFI": 0.5, "SP493": 0.2},
            )
        ],
    )
    outputs = compute_outputs(state)
    assert outputs.recommended_weights != outputs.no_liability_weights
    assert outputs.metrics.expected_return > 0
