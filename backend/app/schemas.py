from typing import Literal

from pydantic import BaseModel, Field


class View(BaseModel):
    name: str
    picking: dict[str, float]
    expected_return: float
    confidence: float = Field(ge=0.0, le=1.0)


class Liability(BaseModel):
    name: str
    kind: Literal["liability", "asset"] = "liability"
    exposure: float = Field(gt=0.0, le=1.0)
    idiosyncratic_vol: float = Field(ge=0.0)
    factor_loadings: dict[str, float]


class AppState(BaseModel):
    views: list[View] = []
    liabilities: list[Liability] = []
    allow_shorting: bool = False
    tau: float = Field(default=0.01, gt=0.0)
    delta: float = Field(default=2.5, gt=0.0)
    target_volatility: float = Field(default=0.12, gt=0.0, le=1.0)


class Metrics(BaseModel):
    expected_return: float
    expected_risk: float
    shortfall_flag: Literal["low", "medium", "high"]


class PortfolioMetrics(BaseModel):
    expected_return: float
    asset_volatility: float
    net_volatility: float


class Outputs(BaseModel):
    mkt_returns: dict[str, float]
    bl_returns: dict[str, float]
    no_liability_weights: dict[str, float]
    recommended_weights: dict[str, float]
    metrics: Metrics
    no_liability_metrics: PortfolioMetrics
    recommended_metrics: PortfolioMetrics
    effective_target_volatility: float


class ParseRequest(BaseModel):
    kind: Literal["views", "liabilities"]
    text: str


class ParseResponse(BaseModel):
    items: list[View] | list[Liability]
    notes: str | None = None
