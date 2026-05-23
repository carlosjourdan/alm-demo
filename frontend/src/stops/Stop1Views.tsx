import { DualInput } from "../inputs/DualInput";
import { ViewsForm } from "../inputs/ViewsForm";
import { useAppStore } from "../store/store";
import type { View } from "../store/types";

export function Stop1Views() {
  const views = useAppStore((s) => s.inputs.views);
  const setViews = useAppStore((s) => s.setViews);
  const goTo = useAppStore((s) => s.goToStep);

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

      <DualInput
        kind="views"
        onParsed={(items) => setViews(items as View[])}
        renderForm={() => <ViewsForm />}
      />

      {views.length > 0 && (
        <div className="space-y-2">
          {views.map((v) => (
            <div key={v.name} className="bg-blue-50 border border-blue-200 rounded-lg p-3 text-sm">
              <strong>{v.name}</strong> · E[R-Rf] {(v.expected_return * 100).toFixed(1)}% · conf {(v.confidence * 100).toFixed(0)}%
            </div>
          ))}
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
