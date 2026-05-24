import { useAppStore } from "../store/store";

const labels = ["Views", "Returns", "No-liability portfolio", "Liabilities", "Recommended"];

export function StepIndicator() {
  const current = useAppStore((s) => s.currentStep);
  const goTo = useAppStore((s) => s.goToStep);
  const target = useAppStore((s) => s.inputs.target_volatility);
  const setTarget = useAppStore((s) => s.setTargetVolatility);
  const effective = useAppStore((s) => s.outputs?.effective_target_volatility);

  const clampedNote =
    effective !== undefined && Math.abs(effective - target) > 5e-4 ? (
      <span
        className="text-orange-600 ml-1"
        title={`Raised to ${(effective * 100).toFixed(1)}% (feasibility floor)`}
      >
        → {(effective * 100).toFixed(1)}%
      </span>
    ) : null;

  return (
    <nav className="sticky top-0 z-10 bg-white/95 backdrop-blur border-b border-slate-200">
      <div className="max-w-4xl mx-auto px-6 py-3 flex items-center gap-2">
        {[1, 2, 3, 4, 5].map((n) => (
          <button
            key={n}
            onClick={() => goTo(n as 1 | 2 | 3 | 4 | 5)}
            className={
              "px-3 py-1.5 rounded-full text-xs font-medium transition " +
              (current === n
                ? "bg-blue-600 text-white"
                : "bg-slate-100 text-slate-600 hover:bg-slate-200")
            }
          >
            <span className="font-bold mr-1.5">{n}</span>
            {labels[n - 1]}
          </button>
        ))}
        <div className="ml-auto flex items-center gap-3 text-xs text-slate-600">
          <label htmlFor="target-vol" className="font-medium" title="Without liabilities: target σ of the asset portfolio. With liabilities: target σ of net-of-liability returns (funding-gap σ).">Target risk (σ)</label>
          <input
            id="target-vol"
            type="range"
            min={0.04}
            max={0.25}
            step={0.005}
            value={target}
            onChange={(e) => setTarget(Number(e.target.value))}
            className="w-32 accent-blue-600"
          />
          <span className="font-semibold tabular-nums w-12">
            {(target * 100).toFixed(1)}%{clampedNote}
          </span>
        </div>
      </div>
    </nav>
  );
}
