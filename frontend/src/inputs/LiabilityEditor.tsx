import { useState } from "react";
import { PercentInput } from "./PercentInput";
import type { Liability } from "../store/types";

const RISK_FACTORS = ["MAG7", "SP493", "MSCI_EU", "MSCI_JP", "MSCI_CN", "GFI"];

interface LiabilityEditorProps {
  initial: Liability;
  onSave: (lia: Liability) => void;
  onCancel: () => void;
  submitLabel?: string;
}

export function LiabilityEditor({
  initial,
  onSave,
  onCancel,
  submitLabel = "Save",
}: LiabilityEditorProps) {
  const [draft, setDraft] = useState<Liability>({
    ...initial,
    factor_loadings: { ...initial.factor_loadings },
  });

  function setLoading(rf: string, val: number) {
    setDraft((d) => ({ ...d, factor_loadings: { ...d.factor_loadings, [rf]: val } }));
  }

  return (
    <div className="bg-white border border-slate-200 rounded-xl p-4">
      <div className="flex flex-wrap gap-3 items-end">
        {/* Kind toggle */}
        <div className="flex flex-col gap-1">
          <label className="text-[10px] uppercase text-slate-500 font-medium">Kind</label>
          <div className="inline-flex bg-slate-200 rounded-lg p-1 text-xs font-medium">
            <button
              type="button"
              className={
                "px-3 py-1 rounded-md " +
                (draft.kind === "liability" ? "bg-white text-orange-600 shadow" : "text-slate-600")
              }
              onClick={() => setDraft((d) => ({ ...d, kind: "liability" }))}
            >
              Liability
            </button>
            <button
              type="button"
              className={
                "px-3 py-1 rounded-md " +
                (draft.kind === "asset" ? "bg-white text-green-700 shadow" : "text-slate-600")
              }
              onClick={() => setDraft((d) => ({ ...d, kind: "asset" }))}
            >
              Asset
            </button>
          </div>
        </div>

        {/* Name */}
        <div className="flex flex-col gap-1">
          <label className="text-[10px] uppercase text-slate-500 font-medium">Name</label>
          <input
            className="border border-slate-200 rounded px-2 py-1.5 text-sm w-32"
            value={draft.name}
            onChange={(e) => setDraft((d) => ({ ...d, name: e.target.value }))}
          />
        </div>

        {/* Exposure */}
        <div className="flex flex-col gap-1">
          <label className="text-[10px] uppercase text-slate-500 font-medium">Exposure</label>
          <PercentInput
            value={draft.exposure}
            step={1}
            min={0}
            max={100}
            decimals={1}
            className="border border-slate-200 rounded px-2 py-1.5 text-sm w-20"
            onChange={(val) => setDraft((d) => ({ ...d, exposure: val }))}
          />
        </div>

        {/* Idiosyncratic vol */}
        <div className="flex flex-col gap-1">
          <label className="text-[10px] uppercase text-slate-500 font-medium">Idio vol</label>
          <PercentInput
            value={draft.idiosyncratic_vol}
            step={0.5}
            min={0}
            decimals={1}
            className="border border-slate-200 rounded px-2 py-1.5 text-sm w-16"
            onChange={(val) => setDraft((d) => ({ ...d, idiosyncratic_vol: val }))}
          />
        </div>

        {/* Factor loadings per risk factor */}
        {RISK_FACTORS.map((rf) => (
          <div key={rf} className="flex flex-col gap-1">
            <label className="text-[10px] uppercase text-slate-500 font-medium">{rf}</label>
            <input
              type="number"
              step="0.1"
              className="border border-slate-200 rounded px-2 py-1.5 text-sm w-16"
              value={draft.factor_loadings[rf] ?? 0}
              onChange={(e) => setLoading(rf, Number(e.target.value))}
            />
          </div>
        ))}

        {/* Actions */}
        <div className="flex gap-2 pb-0.5">
          <button
            onClick={() => onSave(draft)}
            className="bg-orange-500 text-white px-3 py-1.5 rounded-md text-xs font-semibold"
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
