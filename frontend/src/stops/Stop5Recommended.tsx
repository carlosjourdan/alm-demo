import { AllocationBars } from "../lib/visx/AllocationBars";
import { useAppStore } from "../store/store";

function Metric({ label, value, color = "text-slate-900" }: { label: string; value: string; color?: string }) {
  return (
    <div className="bg-white border border-slate-200 rounded-md p-3">
      <div className="text-[10px] uppercase tracking-wide text-slate-500">{label}</div>
      <div className={`font-bold text-lg ${color}`}>{value}</div>
    </div>
  );
}

export function Stop5Recommended() {
  const outputs = useAppStore((s) => s.outputs);
  if (!outputs) return null;

  const flagColor =
    outputs.metrics.shortfall_flag === "low"
      ? "text-green-600"
      : outputs.metrics.shortfall_flag === "medium"
        ? "text-yellow-600"
        : "text-red-600";

  return (
    <section className="space-y-5">
      <header className="flex items-center gap-4">
        <span className="flex-none w-12 h-12 rounded-full bg-green-600 text-white text-lg font-bold flex items-center justify-center">
          5
        </span>
        <div>
          <p className="text-xs uppercase tracking-wide text-slate-500">Result · the recommendation</p>
          <h2 className="text-xl font-semibold">…shifted the recommended portfolio</h2>
        </div>
      </header>
      <div className="bg-gradient-to-b from-green-50 to-white border-2 border-green-600 rounded-xl p-6">
        <div className="grid grid-cols-2 gap-6">
          <div>
            <div className="text-[10px] uppercase tracking-wide text-slate-400 mb-1">
              Step 3 · no liabilities
            </div>
            <div className="opacity-50">
              <AllocationBars weights={outputs.no_liability_weights} color="#94a3b8" />
            </div>
          </div>
          <div>
            <div className="text-[10px] uppercase tracking-wide text-green-600 font-semibold mb-1">
              Recommended for you
            </div>
            <AllocationBars weights={outputs.recommended_weights} color="#16a34a" />
          </div>
        </div>
        <div className="grid grid-cols-3 gap-3 mt-6">
          <Metric label="Exp return" value={`${(outputs.metrics.expected_return * 100).toFixed(1)}%`} />
          <Metric label="Exp risk" value={`${(outputs.metrics.expected_risk * 100).toFixed(1)}%`} />
          <Metric label="Shortfall risk" value={outputs.metrics.shortfall_flag} color={flagColor} />
        </div>
      </div>
    </section>
  );
}
