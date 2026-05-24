import { DualInput } from "../inputs/DualInput";
import { NewLiabilityForm } from "../inputs/NewLiabilityForm";
import { LiabilityCard } from "../inputs/LiabilityCard";
import { useAppStore } from "../store/store";
import type { Liability } from "../store/types";

export function Stop4Liabilities() {
  const liabilities = useAppStore((s) => s.inputs.liabilities);
  const setLiabilities = useAppStore((s) => s.setLiabilities);
  const goTo = useAppStore((s) => s.goToStep);

  return (
    <section className="space-y-5">
      <header className="flex items-center gap-4">
        <span className="flex-none w-12 h-12 rounded-full bg-orange-500 text-white text-lg font-bold flex items-center justify-center">
          4
        </span>
        <div>
          <p className="text-xs uppercase tracking-wide text-slate-500">Input · the client's reality</p>
          <h2 className="text-xl font-semibold">Your liabilities</h2>
        </div>
      </header>

      <DualInput
        kind="liabilities"
        onParsed={(items) => setLiabilities([...liabilities, ...(items as Liability[])])}
        renderForm={() => <NewLiabilityForm />}
      />

      {liabilities.length > 0 && (
        <div className="space-y-2">
          {liabilities.map((l, i) => (
            <LiabilityCard
              key={i}
              liability={l}
              onChange={(next) => setLiabilities(liabilities.map((x, j) => (j === i ? next : x)))}
              onRemove={() => setLiabilities(liabilities.filter((_, j) => j !== i))}
            />
          ))}
        </div>
      )}

      <div className="flex justify-end">
        <button
          onClick={() => goTo(5)}
          disabled={liabilities.length === 0}
          className="bg-blue-600 text-white px-5 py-2 rounded-md text-sm font-semibold disabled:opacity-50"
        >
          Continue →
        </button>
      </div>
    </section>
  );
}
