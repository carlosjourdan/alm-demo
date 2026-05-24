import { useState } from "react";
import { PercentInput } from "./PercentInput";
import type { View } from "../store/types";

const RISK_FACTORS = ["MAG7", "SP493", "MSCI_EU", "MSCI_JP", "MSCI_CN", "GFI"];

interface ViewEditorProps {
  initial: View;
  mktReturns: Record<string, number>;
  onSave: (view: View) => void;
  onCancel: () => void;
  submitLabel?: string;
}

export function ViewEditor({
  initial,
  mktReturns,
  onSave,
  onCancel,
  submitLabel = "Save",
}: ViewEditorProps) {
  const [draft, setDraft] = useState<View>({ ...initial, picking: { ...initial.picking } });

  function setPicking(rf: string, val: number) {
    setDraft((d) => ({ ...d, picking: { ...d.picking, [rf]: val } }));
  }

  const mktImplied = RISK_FACTORS.reduce(
    (acc, rf) => acc + (draft.picking[rf] ?? 0) * (mktReturns[rf] ?? 0),
    0,
  );

  return (
    <div className="bg-white border border-slate-200 rounded-xl p-4">
      <div className="flex flex-wrap gap-3 items-end">
        {/* Name */}
        <div className="flex flex-col gap-1">
          <label className="text-[10px] uppercase text-slate-500 font-medium">Name</label>
          <input
            className="border border-slate-200 rounded px-2 py-1.5 text-sm w-28"
            value={draft.name}
            onChange={(e) => setDraft((d) => ({ ...d, name: e.target.value }))}
          />
        </div>

        {/* Picking weights per risk factor */}
        {RISK_FACTORS.map((rf) => (
          <div key={rf} className="flex flex-col gap-1">
            <label className="text-[10px] uppercase text-slate-500 font-medium">{rf}</label>
            <input
              type="number"
              step="0.1"
              className="border border-slate-200 rounded px-2 py-1.5 text-sm w-16"
              value={draft.picking[rf] ?? 0}
              onChange={(e) => setPicking(rf, Number(e.target.value))}
            />
          </div>
        ))}

        {/* Market-implied excess return (read-only) */}
        <div className="flex flex-col gap-1">
          <label className="text-[10px] uppercase text-slate-500 font-medium" title="Market-implied excess return given these weights">
            E[R-Rf] mkt
          </label>
          <div className="border border-slate-100 bg-slate-50 rounded px-2 py-1.5 text-sm w-20 text-slate-500 tabular-nums">
            {(mktImplied * 100).toFixed(2)}%
          </div>
        </div>

        {/* Expected return (view) */}
        <div className="flex flex-col gap-1">
          <label className="text-[10px] uppercase text-slate-500 font-medium">E[R-Rf] view</label>
          <PercentInput
            value={draft.expected_return}
            step={0.5}
            decimals={1}
            className="border border-slate-200 rounded px-2 py-1.5 text-sm w-16"
            onChange={(val) => setDraft((d) => ({ ...d, expected_return: val }))}
          />
        </div>

        {/* Confidence */}
        <div className="flex flex-col gap-1">
          <label className="text-[10px] uppercase text-slate-500 font-medium">Conf</label>
          <PercentInput
            value={draft.confidence}
            step={5}
            min={0}
            max={100}
            decimals={0}
            className="border border-slate-200 rounded px-2 py-1.5 text-sm w-16"
            onChange={(val) => setDraft((d) => ({ ...d, confidence: val }))}
          />
        </div>

        {/* Actions */}
        <div className="flex gap-2 pb-0.5">
          <button
            onClick={() => onSave(draft)}
            className="bg-blue-600 text-white px-3 py-1.5 rounded-md text-xs font-semibold"
          >
            {submitLabel}
          </button>
          <button
            onClick={onCancel}
            className="text-xs text-slate-500 hover:text-slate-700 px-2 py-1.5"
          >
            Cancel
          </button>
        </div>
      </div>
    </div>
  );
}
