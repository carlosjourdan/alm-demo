from dataclasses import dataclass

import numpy as np
import pandas as pd
from pypfopt import EfficientFrontier

from app.compute.alm_frontier import AlmEfficientFrontier
from app.compute.bl import BLResult
from app.compute.data import MarketData
from app.schemas import AppState, PortfolioMetrics


@dataclass(frozen=True)
class ALMResult:
    no_liability_weights: dict[str, float]
    recommended_weights: dict[str, float]
    expected_return: float
    expected_risk: float
    no_liability_metrics: PortfolioMetrics
    recommended_metrics: PortfolioMetrics
    effective_target_volatility: float


def _build_extended_inputs(
    state: AppState, market: MarketData, bl_returns: dict[str, float]
):
    """Mirror dash/alm.py:205 update_extended_risk_factors_store."""
    risk_factors = market.risk_factors
    cov_matrix = market.cov_matrix.copy()

    new_epsilons = [f"eps_{lia.name}" for lia in state.liabilities]
    for eps in new_epsilons:
        cov_matrix[eps] = 0.0
        cov_matrix.loc[eps] = 0.0

    for lia in state.liabilities:
        eps = f"eps_{lia.name}"
        cov_matrix.loc[eps, eps] = lia.idiosyncratic_vol ** 2

    w = pd.DataFrame(
        np.eye(len(risk_factors)),
        index=risk_factors,
        columns=risk_factors,
    )
    w[new_epsilons] = 0

    if state.liabilities:
        new_rows = pd.DataFrame(
            [
                [lia.factor_loadings.get(rf, 0.0) for rf in risk_factors]
                for lia in state.liabilities
            ],
            columns=risk_factors,
            index=[lia.name for lia in state.liabilities],
        )
        new_rows[new_epsilons] = 0
        for lia in state.liabilities:
            new_rows.loc[lia.name, f"eps_{lia.name}"] = 1
        w = pd.concat([w, new_rows])

    cov_extended = w.dot(cov_matrix).dot(w.T)

    bl_series = pd.Series(bl_returns)
    new_returns = pd.Series(
        {
            lia.name: sum(
                lia.factor_loadings.get(rf, 0.0) * bl_series[rf] for rf in risk_factors
            )
            for lia in state.liabilities
        }
    )
    returns_extended = pd.concat([bl_series, new_returns]) if state.liabilities else bl_series

    benchmark_weights = [lia.exposure for lia in state.liabilities]

    return cov_extended, returns_extended, benchmark_weights


def _portfolio_metrics(
    w_assets: dict[str, float],
    market: MarketData,
    bl: BLResult,
    liabilities,
) -> PortfolioMetrics:
    """Compute expected_return, asset_volatility, and net_volatility for a portfolio.

    w_assets: weights keyed on standard risk factor names only.
    liabilities: list[Liability] from AppState.

    net_volatility is always computed as sqrt((w - L_agg)^T Σ (w - L_agg) + idio_sum),
    which is the textbook surplus volatility / funding-gap σ.  When liabilities is empty,
    L_agg = 0 so net_volatility == asset_volatility.
    """
    risk_factors = market.risk_factors
    bl_cov = bl.bl_cov  # standard-factor BL posterior covariance

    # Build weight vector aligned to risk_factors order
    w = np.array([w_assets.get(rf, 0.0) for rf in risk_factors])

    # Expected return: w · bl_returns (standard factors only)
    bl_ret = np.array([bl.bl_returns[rf] for rf in risk_factors])
    exp_return = float(w.dot(bl_ret))

    # Asset volatility: sqrt(w^T Σ_std w)
    cov_mat = bl_cov.loc[risk_factors, risk_factors].to_numpy()
    asset_var = float(w.dot(cov_mat).dot(w))
    asset_vol = float(np.sqrt(max(0.0, asset_var)))

    # Net volatility: surplus formulation — always uses L_agg regardless of portfolio type
    # Sign convention: liabilities +e·L (we owe, hedge), assets -e·L (we own, diversify)
    l_agg = np.zeros(len(risk_factors))
    sigma_l_idio_sq = 0.0
    for lia in liabilities:
        e = lia.exposure
        sign = -1.0 if lia.kind == "asset" else 1.0
        loadings = np.array([lia.factor_loadings.get(rf, 0.0) for rf in risk_factors])
        l_agg += sign * e * loadings
        sigma_l_idio_sq += (e * lia.idiosyncratic_vol) ** 2

    net_factor = w - l_agg
    net_var = float(net_factor.dot(cov_mat).dot(net_factor)) + sigma_l_idio_sq
    net_vol = float(np.sqrt(max(0.0, net_var)))

    return PortfolioMetrics(
        expected_return=exp_return,
        asset_volatility=asset_vol,
        net_volatility=net_vol,
    )


def _std_vol(weights: dict[str, float], cov_matrix: pd.DataFrame, n_std: int) -> float:
    """Return sqrt(w_std^T Σ_std w_std), pulling weights by the cov_matrix's first n_std index keys."""
    std_keys = list(cov_matrix.index[:n_std])
    w_std = pd.Series({k: weights.get(k, 0.0) for k in std_keys})
    std_cov = cov_matrix.iloc[:n_std, :n_std]
    return float(np.sqrt(max(0.0, w_std.dot(std_cov).dot(w_std))))


def _net_vol_std_block(
    weights: dict[str, float],
    cov_matrix: pd.DataFrame,
    n_std: int,
    L_agg: np.ndarray,
    idio_sum: float,
) -> float:
    """Return sqrt((w_std - L_agg)^T Σ_std (w_std - L_agg) + idio_sum).

    This is the textbook surplus / funding-gap σ: the volatility of net-of-liability returns.
    """
    std_keys = list(cov_matrix.index[:n_std])
    w_std = np.array([weights.get(k, 0.0) for k in std_keys])
    std_cov = cov_matrix.iloc[:n_std, :n_std].to_numpy()
    net = w_std - L_agg
    net_var = float(net.dot(std_cov).dot(net)) + idio_sum
    return float(np.sqrt(max(0.0, net_var)))


def _aggregated_liability_factors(
    state: "AppState", risk_factors: list[str]
) -> "tuple[np.ndarray, float]":
    """Return (L_agg_signed, idio_variance_sum) for the surplus-volatility constraint.

    Sign convention: liabilities contribute +e·L (we owe → optimizer hedges by
    tracking the liability's factor profile). Assets contribute -e·L (we already
    own → optimizer diversifies away from the asset's factor profile). Idio
    variance is always positive (it adds to total wealth variance regardless of
    sign — the random epsilon is real either way).

    Net wealth change: ΔW = (w_a − L_agg_signed)·r + idio
    where L_agg_signed = Σ_liab e·L − Σ_assets e·L
    """
    L_agg = np.zeros(len(risk_factors))
    idio_sum = 0.0
    for lia in state.liabilities:
        sign = -1.0 if lia.kind == "asset" else 1.0
        for i, rf in enumerate(risk_factors):
            L_agg[i] += sign * lia.exposure * lia.factor_loadings.get(rf, 0.0)
        idio_sum += (lia.exposure * lia.idiosyncratic_vol) ** 2
    return L_agg, idio_sum


def _solve_with_target(
    expected_returns: pd.Series,
    cov_matrix: pd.DataFrame,
    bounds: tuple[int, int],
    target_volatility: float,
    n_benchmark_assets: int = 0,
    benchmark_weights: list[float] | None = None,
    liability_factor_aggregate: np.ndarray | None = None,
    liability_idio_variance: float = 0.0,
) -> tuple[dict[str, float], float]:
    """Return (weights, achieved_vol).

    When liability_factor_aggregate is provided (ALM path):
      - efficient_risk constrains net-of-liability variance
      - achieved = net-of-liability σ = sqrt((w_std - L_agg)^T Σ_std (w_std - L_agg) + idio_sum)
      - target is clamped up to max(min_net_vol, sqrt(idio_sum)) so constraint is always feasible

    Without liability_factor_aggregate (no-lia path):
      - efficient_risk constrains std-asset variance (legacy behavior)
      - achieved = std-asset σ
    """
    n_std = len(expected_returns) - n_benchmark_assets
    has_lia = liability_factor_aggregate is not None

    def make_ef():
        if n_benchmark_assets > 0:
            return AlmEfficientFrontier(
                expected_returns=expected_returns,
                cov_matrix=cov_matrix,
                n_benchmark_assets=n_benchmark_assets,
                benchmkar_weights=benchmark_weights or [],
                weight_bounds=bounds,
                liability_factor_aggregate=liability_factor_aggregate,
                liability_idio_variance=liability_idio_variance,
            )
        return EfficientFrontier(
            expected_returns=expected_returns,
            cov_matrix=cov_matrix,
            weight_bounds=bounds,
        )

    # Probe min feasible vol on a fresh instance (uses the same objective as efficient_risk)
    probe = make_ef()
    probe.min_volatility()
    probe_weights = dict(probe.clean_weights())
    if has_lia:
        min_vol = _net_vol_std_block(
            probe_weights, cov_matrix, n_std, liability_factor_aggregate, liability_idio_variance
        )
        # Also ensure the target is above the idio floor (RHS of constraint must be >= 0)
        idio_floor = float(np.sqrt(max(0.0, liability_idio_variance)))
        min_vol = max(min_vol, idio_floor)
    elif n_benchmark_assets > 0:
        min_vol = _std_vol(probe_weights, cov_matrix, n_std)
    else:
        min_vol = float(probe.portfolio_performance(verbose=False)[1])

    # Clamp upward with a tiny margin so the constraint isn't on the boundary
    effective = max(target_volatility, min_vol + 1e-6)

    # Solve at the effective target on a fresh instance
    ef = make_ef()
    weights = dict(ef.efficient_risk(effective))

    # Compute the ACTUAL achieved vol (matches slider semantic)
    if has_lia:
        achieved = _net_vol_std_block(
            weights, cov_matrix, n_std, liability_factor_aggregate, liability_idio_variance
        )
    elif n_benchmark_assets > 0:
        achieved = _std_vol(weights, cov_matrix, n_std)
    else:
        achieved = float(ef.portfolio_performance(verbose=False)[1])

    return weights, achieved


def compute_alm(state: AppState, market: MarketData, bl: BLResult) -> ALMResult:
    bounds = (-1, 1) if state.allow_shorting else (0, 1)

    # No-liabilities portfolio: constrains std-asset σ (slider semantic for no-lia path)
    no_lia_weights, effective_no_lia = _solve_with_target(
        expected_returns=pd.Series(bl.bl_returns),
        cov_matrix=bl.bl_cov,
        bounds=bounds,
        target_volatility=state.target_volatility,
    )

    no_lia_metrics = _portfolio_metrics(
        no_lia_weights, market, bl, state.liabilities
    )

    if not state.liabilities:
        # Recommended == no-lia; effective_target is std-asset σ
        perf = EfficientFrontier(
            expected_returns=pd.Series(bl.bl_returns),
            cov_matrix=bl.bl_cov,
            weight_bounds=bounds,
        )
        perf.set_weights(no_lia_weights)
        perf_vals = perf.portfolio_performance(verbose=False)
        return ALMResult(
            no_liability_weights=no_lia_weights,
            recommended_weights=no_lia_weights,
            expected_return=perf_vals[0],
            expected_risk=perf_vals[1],
            no_liability_metrics=no_lia_metrics,
            recommended_metrics=no_lia_metrics,
            effective_target_volatility=effective_no_lia,
        )

    # ALM path: compute aggregated liability factor loadings + idio variance
    risk_factors = market.risk_factors
    L_agg, idio_sum = _aggregated_liability_factors(state, risk_factors)

    # ALM-aware portfolio with pinned liability exposures + net-vol constraint
    cov_ext, returns_ext, benchmark_weights = _build_extended_inputs(
        state, market, bl.bl_returns
    )
    # L_agg is over the standard risk factors (first n_std columns of cov_ext)
    recommended, effective_rec = _solve_with_target(
        expected_returns=returns_ext,
        cov_matrix=cov_ext,
        bounds=bounds,
        target_volatility=state.target_volatility,
        n_benchmark_assets=len(state.liabilities),
        benchmark_weights=benchmark_weights,
        liability_factor_aggregate=L_agg,
        liability_idio_variance=idio_sum,
    )

    # In the ALM path, effective_target_volatility is the net-of-liability σ achieved
    # (the slider now controls this quantity — see plan for the dual-meaning spec)
    effective_target = effective_rec

    weights_series = pd.Series(recommended)
    exp_return = float(weights_series.dot(returns_ext))
    exp_risk = float(np.sqrt(weights_series.dot(cov_ext).dot(weights_series)))

    # Standard-factor portion of recommended weights (exclude liability synthetic names)
    lia_names = {lia.name for lia in state.liabilities}
    rec_assets = {k: v for k, v in recommended.items() if k not in lia_names}
    rec_metrics = _portfolio_metrics(
        rec_assets, market, bl, state.liabilities
    )

    return ALMResult(
        no_liability_weights=no_lia_weights,
        recommended_weights=recommended,
        expected_return=exp_return,
        expected_risk=exp_risk,
        no_liability_metrics=no_lia_metrics,
        recommended_metrics=rec_metrics,
        effective_target_volatility=effective_target,
    )
