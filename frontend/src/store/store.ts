import { create } from "zustand";
import type { AppStateInputs, Liability, Outputs, View } from "./types";

interface StoreState {
  inputs: AppStateInputs;
  outputs: Outputs | null;
  currentStep: 1 | 2 | 3 | 4 | 5;
  lastError: string | null;

  setViews: (views: View[]) => void;
  addView: (view: View) => void;
  removeView: (name: string) => void;
  setLiabilities: (lia: Liability[]) => void;
  setAllowShorting: (b: boolean) => void;
  setTargetVolatility: (val: number) => void;
  setOutputs: (out: Outputs) => void;
  setError: (msg: string | null) => void;
  goToStep: (step: 1 | 2 | 3 | 4 | 5) => void;
  reset: () => void;
}

const emptyInputs: AppStateInputs = {
  views: [],
  liabilities: [],
  allow_shorting: false,
  tau: 0.01,
  delta: 2.5,
  target_volatility: 0.12,
};

export const useAppStore = create<StoreState>((set) => ({
  inputs: emptyInputs,
  outputs: null,
  currentStep: 1,
  lastError: null,

  setViews: (views) => set((s) => ({ inputs: { ...s.inputs, views } })),
  addView: (view) => set((s) => ({ inputs: { ...s.inputs, views: [...s.inputs.views, view] } })),
  removeView: (name) =>
    set((s) => ({
      inputs: { ...s.inputs, views: s.inputs.views.filter((v) => v.name !== name) },
    })),
  setLiabilities: (liabilities) => set((s) => ({ inputs: { ...s.inputs, liabilities } })),
  setAllowShorting: (b) => set((s) => ({ inputs: { ...s.inputs, allow_shorting: b } })),
  setTargetVolatility: (val) => set((s) => ({ inputs: { ...s.inputs, target_volatility: val } })),
  setOutputs: (out) => set({ outputs: out, lastError: null }),
  setError: (msg) => set({ lastError: msg }),
  goToStep: (step) => set({ currentStep: step }),
  reset: () => set({ inputs: emptyInputs, outputs: null, currentStep: 1, lastError: null }),
}));
