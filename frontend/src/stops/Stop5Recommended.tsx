import { MetricBlock } from "../lib/MetricBlock";
import { AllocationBars } from "../lib/visx/AllocationBars";
import { DeltaBars } from "../lib/visx/DeltaBars";
import { useAppStore } from "../store/store";

const RISK_FACTORS = ["MAG7", "SP493", "MSCI_EU", "MSCI_JP", "MSCI_CN", "GFI"];

export function Stop5Recommended() {
  const outputs = useAppStore((s) => s.outputs);
  if (!outputs) return null;

  const noLia = outputs.no_liability_weights;
  const rec = outputs.recommended_weights;

  // Standard-asset keys only (filter out liability synthetics)
  const keys = RISK_FACTORS.filter(
    (k) => Math.abs(rec[k] ?? 0) > 1e-6 || Math.abs(noLia[k] ?? 0) > 1e-6,
  );
  const delta = Object.fromEntries(
    keys.map((k) => [k, (rec[k] ?? 0) - (noLia[k] ?? 0)]),
  );
  const maxAlloc = Math.max(0.1, ...keys.map((k) => Math.max(rec[k] ?? 0, noLia[k] ?? 0)));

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
        <div className="grid grid-cols-3 gap-4">
          <div>
            <div className="text-[10px] uppercase tracking-wide text-slate-400 mb-1">
              No liabilities
            </div>
            <div className="opacity-60">
              <AllocationBars
                weights={noLia}
                color="#94a3b8"
                keys={keys}
                maxV={maxAlloc}
                width={280}
              />
            </div>
            <div className="mt-3">
              <MetricBlock
                label="No liabilities"
                metrics={outputs.no_liability_metrics}
                netHighlight="bad"
              />
            </div>
          </div>
          <div>
            <div className="text-[10px] uppercase tracking-wide text-orange-600 font-semibold mb-1">
              Impact of ALM
            </div>
            <DeltaBars delta={delta} keys={keys} width={280} />
          </div>
          <div>
            <div className="text-[10px] uppercase tracking-wide text-green-700 font-semibold mb-1">
              Recommended for you
            </div>
            <AllocationBars
              weights={rec}
              color="#16a34a"
              keys={keys}
              maxV={maxAlloc}
              width={280}
            />
            <div className="mt-3">
              <MetricBlock
                label="Recommended"
                metrics={outputs.recommended_metrics}
                netHighlight="good"
              />
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
