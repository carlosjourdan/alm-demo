from app.compute.alm import compute_alm
from app.compute.bl import compute_bl
from app.compute.data import load_market_data
from app.schemas import AppState, Metrics, Outputs


def _shortfall_flag(expected_risk: float) -> str:
    if expected_risk < 0.10:
        return "low"
    if expected_risk < 0.18:
        return "medium"
    return "high"


def compute_outputs(state: AppState) -> Outputs:
    market = load_market_data()
    bl = compute_bl(state, market)
    alm = compute_alm(state, market, bl)

    return Outputs(
        mkt_returns=bl.mkt_returns,
        bl_returns=bl.bl_returns,
        no_liability_weights=alm.no_liability_weights,
        recommended_weights=alm.recommended_weights,
        metrics=Metrics(
            expected_return=alm.expected_return,
            expected_risk=alm.expected_risk,
            shortfall_flag=_shortfall_flag(alm.expected_risk),
        ),
        no_liability_metrics=alm.no_liability_metrics,
        recommended_metrics=alm.recommended_metrics,
        effective_target_volatility=alm.effective_target_volatility,
    )
