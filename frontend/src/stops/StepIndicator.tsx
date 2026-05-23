import { useAppStore } from "../store/store";

const labels = ["Views", "Returns", "No-liability portfolio", "Liabilities", "Recommended"];

export function StepIndicator() {
  const current = useAppStore((s) => s.currentStep);
  const goTo = useAppStore((s) => s.goToStep);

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
      </div>
    </nav>
  );
}
