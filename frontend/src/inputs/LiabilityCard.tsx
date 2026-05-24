import { useState } from "react";
import { LiabilityEditor } from "./LiabilityEditor";
import type { Liability } from "../store/types";

interface LiabilityCardProps {
  liability: Liability;
  onChange: (next: Liability) => void;
  onRemove: () => void;
}

export function LiabilityCard({ liability, onChange, onRemove }: LiabilityCardProps) {
  const [editing, setEditing] = useState(false);

  if (editing) {
    return (
      <LiabilityEditor
        initial={liability}
        onSave={(l) => {
          onChange(l);
          setEditing(false);
        }}
        onCancel={() => setEditing(false)}
        submitLabel="Save"
      />
    );
  }

  const isAsset = liability.kind === "asset";
  const cardClass = isAsset
    ? "bg-green-50 border border-green-200 rounded-lg p-3 text-sm flex items-center gap-3"
    : "bg-orange-50 border border-orange-200 rounded-lg p-3 text-sm flex items-center gap-3";
  const chipClass = isAsset
    ? "text-[10px] font-semibold uppercase tracking-wide text-green-700 bg-green-100 border border-green-300 rounded px-1.5 py-0.5"
    : "text-[10px] font-semibold uppercase tracking-wide text-orange-700 bg-orange-100 border border-orange-300 rounded px-1.5 py-0.5";
  const editClass = isAsset
    ? "text-xs text-green-700 hover:underline"
    : "text-xs text-orange-600 hover:underline";

  return (
    <div className={cardClass}>
      <span className={chipClass}>{isAsset ? "Asset" : "Liability"}</span>
      <div className="flex-1">
        <strong>{liability.name}</strong> · exposure {(liability.exposure * 100).toFixed(0)}%
        {" "}· idio vol {(liability.idiosyncratic_vol * 100).toFixed(1)}%
      </div>
      <button
        onClick={() => setEditing(true)}
        className={editClass}
      >
        Edit
      </button>
      <button
        onClick={onRemove}
        className="text-xs text-red-600 hover:underline"
      >
        Remove
      </button>
    </div>
  );
}
