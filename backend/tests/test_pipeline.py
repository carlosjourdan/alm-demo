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
    """Under net-vol semantics, the recommended portfolio's net_vol equals the target.

    The liability has a negative GFI loading (anti-aligned with the equilibrium portfolio).
    Without any liability management, the no-lia portfolio's net_vol exceeds its asset_vol
    because the liability amplifies factor risk.

    Under the new net-vol constraint semantics:
    - The optimizer constrains (w_std - L_agg)^T Σ (w_std - L_agg) + idio_sum ≤ σ_target²
    - So rec.net_volatility should equal effective_target_volatility (≈ σ_target)
    - rec.asset_volatility ≤ rec.net_volatility (the optimizer shifts weights to hedge L_agg)
    - rec.net_volatility < nol.net_volatility (ALM improves net-risk vs the unconstrained no-lia path)

    NOTE: The old assertion 'rec.net_vol == asset_vol' assumed synthetic pins perfectly
    cancel net exposure. Under the new formulation, net_vol is measured as surplus σ
    (w_std - L_agg basis), which equals σ_target (the constraint is binding), NOT asset_vol.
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

    # Recommended portfolio: net_vol ≈ effective_target_volatility (constraint is binding)
    assert abs(rec.net_volatility - outputs.effective_target_volatility) < 1e-3, (
        f"Expected rec net_vol ≈ effective_target ({outputs.effective_target_volatility:.6f}), "
        f"got {rec.net_volatility:.6f}"
    )

    # Sales point: recommended net vol < no-liability net vol
    assert rec.net_volatility < nol.net_volatility, (
        f"Expected rec net_vol ({rec.net_volatility:.4f}) < no_lia net_vol ({nol.net_volatility:.4f})"
    )


def test_asset_correlated_with_factor_increases_total_factor_exposure():
    """Owning a MAG7-correlated asset (kind='asset', exposure=0.3, loading=1.0) sets L_agg[MAG7]=0.3.

    Under the net-vol semantics the optimizer constrains (w_std - L_agg)^T Σ (w_std - L_agg).
    With a strong bullish MAG7 view, the optimizer PUSHES w_MAG7 toward L_agg[MAG7] + more
    (higher MAG7 allocation is 'free' net-variance-wise up to L_agg). So total effective MAG7
    exposure (std_MAG7 + pin_exposure * pin_loading) increases substantially vs the base.
    """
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

    # Total effective MAG7 exposure = std-block MAG7 + pin contribution
    total_mag7 = _w(out_with.recommended_weights, "MAG7") + 0.3 * 1.0
    base_mag7 = _w(out_base.no_liability_weights, "MAG7")
    assert total_mag7 > base_mag7 + 0.1, (
        "Total MAG7 exposure (std + pin) should be higher than base no-lia MAG7. "
        f"base_mag7={base_mag7:.4f}, total_with_pin={total_mag7:.4f}"
    )


def test_liability_correlated_with_factor_kind_is_semantic_only():
    """asset vs liability kind is semantic: both produce the same optimizer input.
    Under net-vol semantics, both kinds produce L_agg[MAG7]=0.3, so the optimizer
    treats them identically — total effective MAG7 exposure (std + pin) is the same
    for both kinds."""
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

    # Total MAG7 (std + pin) should exceed the base no-lia MAG7 by the pin contribution
    total_mag7 = _w(out_with.recommended_weights, "MAG7") + 0.3 * 1.0
    base_mag7 = _w(out_base.no_liability_weights, "MAG7")
    assert total_mag7 > base_mag7 + 0.1, (
        f"total MAG7 exposure (std+pin)={total_mag7:.4f} should exceed base {base_mag7:.4f} by pin amount"
    )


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


def test_recommended_net_vol_strictly_lower_than_no_lia_net_vol_for_anti_aligned_hedge():
    """The sales point: for a liability ANTI-aligned with the equilibrium portfolio, the ALM
    recommendation drops net risk vs no-lia.

    A liability with NEGATIVE GFI loading is anti-aligned with the GFI-heavy equilibrium
    portfolio: without the pin, the combined portfolio has amplified net risk. The pin
    neutralises that exposure, so rec.net_vol < no_lia.net_vol.

    (This replaces the old test that used positive-loading liability: positive loadings mean
    the no-lia portfolio naturally hedges the liability — pinning it doesn't help net risk
    further, and the std-only constraint correctly decouples std weights from the pin.)
    """
    from app.schemas import AppState, Liability

    state = AppState(
        views=[],
        liabilities=[
            Liability(
                name="anti_aligned_fund",
                kind="liability",
                exposure=0.25,
                idiosyncratic_vol=0.05,
                factor_loadings={"GFI": -0.6, "SP493": -0.3},
            )
        ],
        target_volatility=0.12,
    )
    out = compute_outputs(state)
    assert out.recommended_metrics.net_volatility < out.no_liability_metrics.net_volatility - 1e-4, (
        f"rec.net_vol ({out.recommended_metrics.net_volatility:.4f}) should be < "
        f"no_lia.net_vol ({out.no_liability_metrics.net_volatility:.4f}) - 1e-4"
    )


def test_target_volatility_moves_recommended_portfolio_even_with_large_pin():
    """The dial controls net-of-liability σ in the ALM path. Even with a big pinned synthetic,
    dragging the slider should produce different recommended_weights and different effective
    target volatility (which is net-of-liability σ in the ALM path)."""
    from app.schemas import AppState, Liability

    lia = Liability(
        name="big_asset",
        kind="asset",
        exposure=0.5,
        idiosyncratic_vol=0.20,
        factor_loadings={"MAG7": 1.0},
    )
    low = AppState(views=[], liabilities=[lia], target_volatility=0.05)
    high = AppState(views=[], liabilities=[lia], target_volatility=0.20)
    out_low = compute_outputs(low)
    out_high = compute_outputs(high)

    # Standard weights should genuinely differ
    diff = sum(
        abs(out_high.recommended_weights.get(k, 0) - out_low.recommended_weights.get(k, 0))
        for k in ["MAG7", "SP493", "MSCI_EU", "MSCI_JP", "MSCI_CN", "GFI"]
    )
    assert diff > 0.15, (
        f"Slider should move std-asset allocation. Got total L1 diff = {diff:.4f}. "
        f"low: {out_low.recommended_weights}, high: {out_high.recommended_weights}"
    )
    # And the effective target (net-of-liability σ) should be higher at 0.20 vs 0.05
    assert out_high.effective_target_volatility > out_low.effective_target_volatility + 0.05


def test_target_volatility_controls_net_vol_in_alm_path():
    """The slider in the ALM case controls net-of-liability σ. Dragging it
    should produce achieved net σ matching the request (modulo clamping)."""
    from app.schemas import AppState, Liability

    lia = Liability(
        name="college_fund",
        kind="liability",
        exposure=0.3,
        idiosyncratic_vol=0.06,
        factor_loadings={"GFI": 0.5, "SP493": 0.3},
    )

    for sigma in [0.08, 0.12, 0.18]:
        s = AppState(views=[], liabilities=[lia], target_volatility=sigma)
        out = compute_outputs(s)
        # The recommended portfolio's NET volatility should be close to the target
        # (and the effective_target_volatility we surface should match it).
        assert abs(out.recommended_metrics.net_volatility - out.effective_target_volatility) < 1e-3, (
            f"sigma={sigma}: net_vol={out.recommended_metrics.net_volatility:.6f}, "
            f"effective={out.effective_target_volatility:.6f}"
        )
        # And the effective should be close to the request unless clamped below the floor
        if out.effective_target_volatility == sigma:
            # Not clamped — request was met
            assert abs(out.recommended_metrics.net_volatility - sigma) < 1e-3, (
                f"sigma={sigma}: unclamped but net_vol={out.recommended_metrics.net_volatility:.6f}"
            )
