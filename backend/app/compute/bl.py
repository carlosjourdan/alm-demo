from dataclasses import dataclass

import pandas as pd
from pypfopt import BlackLittermanModel, black_litterman

from app.compute.data import MarketData
from app.schemas import AppState


@dataclass(frozen=True)
class BLResult:
    mkt_returns: dict[str, float]
    bl_returns: dict[str, float]
    bl_cov: pd.DataFrame


def market_implied_prior(market: MarketData, delta: float) -> pd.Series:
    return black_litterman.market_implied_prior_returns(
        market.market_caps, delta, market.cov_matrix
    )


def compute_bl(state: AppState, market: MarketData) -> BLResult:
    prior = market_implied_prior(market, state.delta)

    if not state.views:
        return BLResult(
            mkt_returns=prior.to_dict(),
            bl_returns=prior.to_dict(),
            bl_cov=market.cov_matrix.copy(),
        )

    risk_factors = market.risk_factors
    P = pd.DataFrame(
        [[v.picking.get(rf, 0.0) for rf in risk_factors] for v in state.views]
    ).to_numpy()
    Q = pd.Series([v.expected_return for v in state.views]).to_numpy()
    confidences = [v.confidence for v in state.views]

    omega = BlackLittermanModel.idzorek_method(
        view_confidences=confidences,
        cov_matrix=market.cov_matrix.to_numpy(),
        pi=prior,
        Q=Q,
        P=P,
        tau=state.tau,
        risk_aversion=state.delta,
    )

    bl_model = BlackLittermanModel(
        cov_matrix=market.cov_matrix,
        pi=prior,
        P=P,
        Q=Q,
        omega=omega,
        tau=state.tau,
    )

    return BLResult(
        mkt_returns=prior.to_dict(),
        bl_returns=bl_model.bl_returns().to_dict(),
        bl_cov=bl_model.bl_cov(),
    )
