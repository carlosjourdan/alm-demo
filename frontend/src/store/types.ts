export interface View {
  name: string;
  picking: Record<string, number>;
  expected_return: number;
  confidence: number;
}

export interface Liability {
  name: string;
  kind: "liability" | "asset";
  exposure: number;
  idiosyncratic_vol: number;
  factor_loadings: Record<string, number>;
}

export interface AppStateInputs {
  views: View[];
  liabilities: Liability[];
  allow_shorting: boolean;
  tau: number;
  delta: number;
  target_volatility: number;
}

export interface Metrics {
  expected_return: number;
  expected_risk: number;
  shortfall_flag: "low" | "medium" | "high";
}

export interface PortfolioMetrics {
  expected_return: number;
  asset_volatility: number;
  net_volatility: number;
}

export interface Outputs {
  mkt_returns: Record<string, number>;
  bl_returns: Record<string, number>;
  no_liability_weights: Record<string, number>;
  recommended_weights: Record<string, number>;
  metrics: Metrics;
  no_liability_metrics: PortfolioMetrics;
  recommended_metrics: PortfolioMetrics;
  effective_target_volatility: number;
}
