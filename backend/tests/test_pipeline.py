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


def test_pipeline_net_volatility_vs_asset_volatility():
    """With a positive-exposure liability, net_vol behaves correctly for both portfolios.

    The liability has a negative GFI loading, which is anti-correlated with the no-liability
    portfolio's large GFI position, so the net portfolio is riskier than the asset portfolio alone.
    The recommended portfolio pins the liability synthetically, so net_vol == asset_vol.
    """
    state = AppState(
        liabilities=[
            Liability(
                name="pension",
                exposure=0.5,
                idiosyncratic_vol=0.04,
                factor_loadings={"GFI": -1.0, "SP493": 0.0},
            )
        ],
    )
    outputs = compute_outputs(state)
    nol = outputs.no_liability_metrics
    rec = outputs.recommended_metrics

    # No-liability portfolio: net vol should be higher than asset vol
    # (liability exposure not hedged → net exposure carries extra risk)
    assert nol.net_volatility > nol.asset_volatility, (
        f"Expected no_lia net_vol ({nol.net_volatility:.4f}) > asset_vol ({nol.asset_volatility:.4f})"
    )

    # Recommended portfolio: net vol == asset vol (pinned synthetics cancel perfectly)
    assert abs(rec.net_volatility - rec.asset_volatility) < 1e-6, (
        f"Expected rec net_vol ≈ asset_vol, got {rec.net_volatility:.6f} vs {rec.asset_volatility:.6f}"
    )

    # Sales point: recommended net vol < no-liability net vol
    assert rec.net_volatility < nol.net_volatility, (
        f"Expected rec net_vol ({rec.net_volatility:.4f}) < no_lia net_vol ({nol.net_volatility:.4f})"
    )
