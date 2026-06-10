import { describe, expect, it, beforeEach } from "vitest";
import { useAppStore } from "./store";

describe("app store", () => {
  beforeEach(() => {
    useAppStore.getState().reset();
  });

  it("starts with empty inputs and default settings", () => {
    const s = useAppStore.getState().inputs;
    expect(s.views).toEqual([]);
    expect(s.liabilities).toEqual([]);
    expect(s.allow_shorting).toBe(false);
    expect(s.tau).toBe(0.01);
  });

  it("addView appends a view", () => {
    useAppStore.getState().addView({
      name: "v1",
      picking: { MAG7: 1 },
      expected_return: 0.05,
      confidence: 0.5,
    });
    expect(useAppStore.getState().inputs.views).toHaveLength(1);
  });

  it("setOutputs updates outputs slice", () => {
    useAppStore.getState().setOutputs({
      mkt_returns: { MAG7: 0.05 },
      bl_returns: { MAG7: 0.06 },
      no_liability_weights: { MAG7: 1 },
      recommended_weights: { MAG7: 1 },
      metrics: { expected_return: 0.06, expected_risk: 0.1, shortfall_flag: "low" },
      no_liability_metrics: { expected_return: 0.06, asset_volatility: 0.10, net_volatility: 0.14 },
      recommended_metrics: { expected_return: 0.07, asset_volatility: 0.11, net_volatility: 0.11 },
      effective_target_volatility: 0.12,
    });
    expect(useAppStore.getState().outputs?.metrics.shortfall_flag).toBe("low");
  });

  it("currentStep starts at 1 and advances", () => {
    expect(useAppStore.getState().currentStep).toBe(1);
    useAppStore.getState().goToStep(3);
    expect(useAppStore.getState().currentStep).toBe(3);
  });
});
