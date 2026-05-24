from app.compute.pipeline import compute_outputs
from app.schemas import AppState, Liability, View


def _w(weights: dict[str, float], key: str) -> float:
    """Read a weight, defaulting to 0 if absent."""
    return weights.get(key, 0.0)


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


def test_asset_correlated_with_factor_reduces_portfolio_allocation_to_that_factor():
    """Owning an asset correlated with MAG7 should diversify the portfolio AWAY from MAG7."""
    from app.schemas import AppState, Liability, View

    view = View(
        name="MAG7 rocks",
        picking={"MAG7": 1.0, "SP493": -1.0},
        expected_return=0.06,
        confidence=0.7,
    )
    base = AppState(views=[view], liabilities=[], target_volatility=0.12)
    with_asset = AppState(
        views=[view],
        liabilities=[
            Liability(
                name="ai_startup",
                kind="asset",
                exposure=0.3,
                idiosyncratic_vol=0.10,
                factor_loadings={"MAG7": 1.0},
            )
        ],
        target_volatility=0.12,
    )
    out_base = compute_outputs(base)
    out_with = compute_outputs(with_asset)

    assert _w(out_with.recommended_weights, "MAG7") < _w(out_base.no_liability_weights, "MAG7") - 1e-3, (
        "Asset correlated with MAG7 should reduce MAG7 in the standard-asset portfolio. "
        f"no-lia MAG7={_w(out_base.no_liability_weights, 'MAG7'):.4f}, "
        f"with-asset MAG7={_w(out_with.recommended_weights, 'MAG7'):.4f}"
    )


def test_liability_correlated_with_factor_also_shifts_portfolio_via_pin():
    """A liability correlated with MAG7 ALSO shifts the standard portfolio.
    The math is identical to the asset case; kind is semantic only."""
    from app.schemas import AppState, Liability, View

    view = View(
        name="MAG7 rocks",
        picking={"MAG7": 1.0, "SP493": -1.0},
        expected_return=0.06,
        confidence=0.7,
    )
    base = AppState(views=[view], liabilities=[], target_volatility=0.12)
    with_lia = AppState(
        views=[view],
        liabilities=[
            Liability(
                name="mag7_linked_obligation",
                kind="liability",
                exposure=0.3,
                idiosyncratic_vol=0.10,
                factor_loadings={"MAG7": 1.0},
            )
        ],
        target_volatility=0.12,
    )
    out_base = compute_outputs(base)
    out_with = compute_outputs(with_lia)

    assert _w(out_with.recommended_weights, "MAG7") < _w(out_base.no_liability_weights, "MAG7") - 1e-3


def test_uncorrelated_liability_barely_shifts_portfolio_factor_allocations():
    """A liability whose factor loadings are all in a dimension orthogonal-ish to the
    optimal portfolio should leave the std-asset allocations roughly unchanged."""
    from app.schemas import AppState, Liability

    # No views — pure equilibrium prior
    base = AppState(views=[], liabilities=[], target_volatility=0.12)
    # Liability loaded entirely on GFI; idio vol contained
    with_lia = AppState(
        views=[],
        liabilities=[
            Liability(
                name="gfi_only_pin",
                kind="liability",
                exposure=0.1,
                idiosyncratic_vol=0.05,
                factor_loadings={"GFI": 1.0},
            )
        ],
        target_volatility=0.12,
    )
    out_base = compute_outputs(base)
    out_with = compute_outputs(with_lia)

    # The MAG7/SP493/etc allocations shouldn't move by more than a few percentage points
    for k in ["MAG7", "SP493", "MSCI_EU", "MSCI_JP", "MSCI_CN"]:
        shift = abs(_w(out_with.recommended_weights, k) - _w(out_base.no_liability_weights, k))
        assert shift < 0.15, (
            f"Uncorrelated GFI-only liability shouldn't move {k} by {shift:.4f}. "
            "If it does, the model has spurious coupling."
        )


def test_recommended_net_vol_strictly_lower_than_no_lia_net_vol_for_aligned_hedge():
    """The whole sales point: hedging via the pin should drop the asset-minus-liability vol."""
    from app.schemas import AppState, Liability

    state = AppState(
        views=[],
        liabilities=[
            Liability(
                name="college_fund",
                kind="liability",
                exposure=0.25,
                idiosyncratic_vol=0.05,
                factor_loadings={"GFI": 0.6, "SP493": 0.3},
            )
        ],
        target_volatility=0.12,
    )
    out = compute_outputs(state)
    assert out.recommended_metrics.net_volatility < out.no_liability_metrics.net_volatility - 1e-4
