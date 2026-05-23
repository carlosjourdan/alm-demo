from dataclasses import dataclass

import numpy as np
import pandas as pd
from pypfopt import EfficientFrontier

from app.compute.alm_frontier import AlmEfficientFrontier
from app.compute.bl import BLResult
from app.compute.data import MarketData
from app.schemas import AppState


@dataclass(frozen=True)
class ALMResult:
    no_liability_weights: dict[str, float]
    recommended_weights: dict[str, float]
    expected_return: float
    expected_risk: float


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


def compute_alm(state: AppState, market: MarketData, bl: BLResult) -> ALMResult:
    bounds = (-1, 1) if state.allow_shorting else (0, 1)

    # Step 3: portfolio with no liabilities — asset-only max-Sharpe under BL returns.
    ef_no_lia = EfficientFrontier(
        expected_returns=pd.Series(bl.bl_returns),
        cov_matrix=bl.bl_cov,
        weight_bounds=bounds,
    )
    no_lia_weights = dict(ef_no_lia.max_sharpe())

    if not state.liabilities:
        return ALMResult(
            no_liability_weights=no_lia_weights,
            recommended_weights=no_lia_weights,
            expected_return=ef_no_lia.portfolio_performance(verbose=False)[0],
            expected_risk=ef_no_lia.portfolio_performance(verbose=False)[1],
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

    return ALMResult(
        no_liability_weights=no_lia_weights,
        recommended_weights=recommended,
        expected_return=exp_return,
        expected_risk=exp_risk,
    )
