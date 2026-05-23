import { GroupedBarChart, type BarDatum } from "../lib/visx/BarChart";
import { useAppStore } from "../store/store";

export function Stop2Returns() {
  const outputs = useAppStore((s) => s.outputs);
  const goTo = useAppStore((s) => s.goToStep);

  if (!outputs) return null;

  const data: BarDatum[] = Object.keys(outputs.mkt_returns).map((rf) => ({
    label: rf,
    groups: [
      { name: "Market", value: outputs.mkt_returns[rf], color: "#cbd5e1" },
      { name: "With your views", value: outputs.bl_returns[rf], color: "#6366f1" },
    ],
  }));

  return (
    <section className="space-y-5">
      <header className="flex items-center gap-4">
        <span className="flex-none w-12 h-12 rounded-full bg-indigo-500 text-white text-lg font-bold flex items-center justify-center">
          2
        </span>
        <div>
          <p className="text-xs uppercase tracking-wide text-slate-500">Effect · the model responds</p>
          <h2 className="text-xl font-semibold">…shifted expected returns</h2>
        </div>
      </header>
      <div className="bg-white border border-slate-200 rounded-xl p-4">
        <p className="text-xs text-slate-500 mb-2">Market-implied (gray) vs. with-your-views (indigo)</p>
        <GroupedBarChart data={data} />
      </div>
      <div className="flex justify-end">
        <button
          onClick={() => goTo(3)}
          className="bg-blue-600 text-white px-5 py-2 rounded-md text-sm font-semibold"
        >
          Continue →
        </button>
      </div>
    </section>
  );
}
