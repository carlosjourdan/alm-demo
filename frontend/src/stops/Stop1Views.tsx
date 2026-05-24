import { DualInput } from "../inputs/DualInput";
import { ViewsForm } from "../inputs/ViewsForm";
import { useAppStore } from "../store/store";
import type { View } from "../store/types";

export function Stop1Views() {
  const views = useAppStore((s) => s.inputs.views);
  const setViews = useAppStore((s) => s.setViews);
  const outputs = useAppStore((s) => s.outputs);
  const goTo = useAppStore((s) => s.goToStep);

  const mktReturns = outputs?.mkt_returns ?? {};

  return (
    <section className="space-y-5">
      <header className="flex items-center gap-4">
        <span className="flex-none w-12 h-12 rounded-full bg-blue-600 text-white text-lg font-bold flex items-center justify-center">
          1
        </span>
        <div className="flex-1">
          <p className="text-xs uppercase tracking-wide text-slate-500">Input · the client speaks</p>
          <h2 className="text-xl font-semibold">Your views</h2>
        </div>
      </header>

      {Object.keys(mktReturns).length > 0 && (
        <div className="bg-slate-50 border border-slate-200 rounded-xl p-4">
          <div className="text-xs text-slate-500 uppercase tracking-wide mb-2">
            Market-implied excess returns (E[R-Rf]) — anchors for your views
          </div>
          <div className="grid grid-cols-3 sm:grid-cols-6 gap-3">
            {Object.entries(mktReturns).map(([rf, r]) => (
              <div key={rf} className="bg-white border border-slate-200 rounded-md p-2">
                <div className="text-[10px] text-slate-500 uppercase">{rf}</div>
                <div className="font-bold text-slate-900">{(r * 100).toFixed(1)}%</div>
              </div>
            ))}
          </div>
        </div>
      )}

      <DualInput
        kind="views"
        onParsed={(items) => setViews([...views, ...(items as View[])])}
        renderForm={() => <ViewsForm mktReturns={mktReturns} />}
      />

      {views.length > 0 && (
        <div className="space-y-2">
          {views.map((v) => {
            const mktImplied = Object.entries(v.picking).reduce(
              (acc, [rf, w]) => acc + w * (mktReturns[rf] ?? 0),
              0,
            );
            return (
              <div key={v.name} className="bg-blue-50 border border-blue-200 rounded-lg p-3 text-sm">
                <strong>{v.name}</strong> · E[R-Rf] {(v.expected_return * 100).toFixed(1)}%{" "}
                <span className="text-slate-500">(vs {(mktImplied * 100).toFixed(1)}% mkt)</span>
                {" "}· conf {(v.confidence * 100).toFixed(0)}%
              </div>
            );
          })}
        </div>
      )}

      <div className="flex justify-end">
        <button
          onClick={() => goTo(2)}
          disabled={views.length === 0}
          className="bg-blue-600 text-white px-5 py-2 rounded-md text-sm font-semibold disabled:opacity-50"
        >
          Continue →
        </button>
      </div>
    </section>
  );
}
