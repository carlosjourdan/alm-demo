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

  return (
    <div className="bg-orange-50 border border-orange-200 rounded-lg p-3 text-sm flex items-center gap-3">
      <div className="flex-1">
        <strong>{liability.name}</strong> · exposure {(liability.exposure * 100).toFixed(0)}%
        {" "}· idio vol {(liability.idiosyncratic_vol * 100).toFixed(1)}%
      </div>
      <button
        onClick={() => setEditing(true)}
        className="text-xs text-orange-600 hover:underline"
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
