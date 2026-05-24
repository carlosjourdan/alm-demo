import { MetricBlock } from "../lib/MetricBlock";
import { AllocationBars } from "../lib/visx/AllocationBars";
import { useAppStore } from "../store/store";

export function Stop3NoLiability() {
  const outputs = useAppStore((s) => s.outputs);
  const goTo = useAppStore((s) => s.goToStep);

  if (!outputs) return null;

  return (
    <section className="space-y-5">
      <header className="flex items-center gap-4">
        <span className="flex-none w-12 h-12 rounded-full bg-slate-500 text-white text-lg font-bold flex items-center justify-center">
          3
        </span>
        <div>
          <p className="text-xs uppercase tracking-wide text-slate-500">Hypothetical · "in a vacuum"</p>
          <h2 className="text-xl font-semibold">Target portfolio if you had no liabilities</h2>
        </div>
      </header>
      <div className="bg-white border border-slate-200 rounded-xl p-4">
        <AllocationBars weights={outputs.no_liability_weights} color="#94a3b8" />
        <p className="text-xs text-slate-500 mt-2">
          Pure mean-variance optimum given your views. Assumes no obligations — this is what the math says alone.
        </p>
      </div>
      <MetricBlock
        label="No-liabilities portfolio"
        metrics={outputs.no_liability_metrics}
        netHighlight="bad"
      />
      <div className="flex justify-end">
        <button
          onClick={() => goTo(4)}
          className="bg-blue-600 text-white px-5 py-2 rounded-md text-sm font-semibold"
        >
          Continue →
        </button>
      </div>
    </section>
  );
}
