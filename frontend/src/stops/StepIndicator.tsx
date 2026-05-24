import { useAppStore } from "../store/store";

const labels = ["Views", "Returns", "No-liability portfolio", "Liabilities", "Recommended"];

export function StepIndicator() {
  const current = useAppStore((s) => s.currentStep);
  const goTo = useAppStore((s) => s.goToStep);
  const delta = useAppStore((s) => s.inputs.delta);
  const setDelta = useAppStore((s) => s.setDelta);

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
          <label htmlFor="risk-aversion" className="font-medium">Risk aversion (δ)</label>
          <input
            id="risk-aversion"
            type="range"
            min={0.5}
            max={6}
            step={0.1}
            value={delta}
            onChange={(e) => setDelta(Number(e.target.value))}
            className="w-32 accent-blue-600"
          />
          <span className="font-semibold tabular-nums w-8">{delta.toFixed(1)}</span>
        </div>
      </div>
    </nav>
  );
}
