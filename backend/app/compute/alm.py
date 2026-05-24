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
    is_recommended: bool,
) -> PortfolioMetrics:
    """Compute expected_return, asset_volatility, and net_volatility for a portfolio.

    w_assets: weights keyed on standard risk factor names only.
    liabilities: list[Liability] from AppState.
    is_recommended: if True, net_volatility == asset_volatility (pinned synthetics cancel perfectly).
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

    # Net volatility
    if is_recommended:
        # Pinned synthetics perfectly cancel liability cash flows;
        # net portfolio factor exposure = w_assets; idio from pin and liability cancel.
        net_vol = asset_vol
    else:
        # Aggregate liability factor exposure: L_agg[rf] = sum_l( e_l * loadings_l[rf] )
        l_agg = np.zeros(len(risk_factors))
        sigma_l_idio_sq = 0.0
        for lia in liabilities:
            e = lia.exposure
            loadings = np.array([lia.factor_loadings.get(rf, 0.0) for rf in risk_factors])
            l_agg += e * loadings
            sigma_l_idio_sq += (e ** 2) * (lia.idiosyncratic_vol ** 2)

        net_factor = w - l_agg
        net_var = float(net_factor.dot(cov_mat).dot(net_factor)) + sigma_l_idio_sq
        net_vol = float(np.sqrt(max(0.0, net_var)))

    return PortfolioMetrics(
        expected_return=exp_return,
        asset_volatility=asset_vol,
        net_volatility=net_vol,
    )


def compute_alm(state: AppState, market: MarketData, bl: BLResult) -> ALMResult:
    bounds = (-1, 1) if state.allow_shorting else (0, 1)

    # Step 3: portfolio with no liabilities — asset-only max-Sharpe under BL returns.
    ef_no_lia = EfficientFrontier(
        expected_returns=pd.Series(bl.bl_returns),
        cov_matrix=bl.bl_cov,
        weight_bounds=bounds,
    )
    no_lia_weights = dict(ef_no_lia.max_sharpe())

    no_lia_metrics = _portfolio_metrics(
        no_lia_weights, market, bl, state.liabilities, is_recommended=False
    )

    if not state.liabilities:
        perf = ef_no_lia.portfolio_performance(verbose=False)
        return ALMResult(
            no_liability_weights=no_lia_weights,
            recommended_weights=no_lia_weights,
            expected_return=perf[0],
            expected_risk=perf[1],
            no_liability_metrics=no_lia_metrics,
            recommended_metrics=no_lia_metrics,
        )

    # Step 5: ALM-aware portfolio with pinned liability exposures.
    cov_ext, returns_ext, benchmark_weights = _build_extended_inputs(
        state, market, bl.bl_returns
    )
    ef_alm = AlmEfficientFrontier(
        expected_returns=returns_ext,
        cov_matrix=cov_ext,
        n_benchmark_assets=len(state.liabilities),
        benchmkar_weights=benchmark_weights,
        weight_bounds=bounds,
    )
    recommended = dict(ef_alm.max_sharpe())

    weights_series = pd.Series(recommended)
    exp_return = float(weights_series.dot(returns_ext))
    exp_risk = float(np.sqrt(weights_series.dot(cov_ext).dot(weights_series)))

    # Standard-factor portion of recommended weights (exclude liability synthetic names)
    lia_names = {lia.name for lia in state.liabilities}
    rec_assets = {k: v for k, v in recommended.items() if k not in lia_names}
    rec_metrics = _portfolio_metrics(
        rec_assets, market, bl, state.liabilities, is_recommended=True
    )

    return ALMResult(
        no_liability_weights=no_lia_weights,
        recommended_weights=recommended,
        expected_return=exp_return,
        expected_risk=exp_risk,
        no_liability_metrics=no_lia_metrics,
        recommended_metrics=rec_metrics,
    )
