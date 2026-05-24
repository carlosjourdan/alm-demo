import { useState } from "react";
import { ViewEditor } from "./ViewEditor";
import type { View } from "../store/types";

interface ViewCardProps {
  view: View;
  mktReturns: Record<string, number>;
  onChange: (next: View) => void;
  onRemove: () => void;
}

export function ViewCard({ view, mktReturns, onChange, onRemove }: ViewCardProps) {
  const [editing, setEditing] = useState(false);

  if (editing) {
    return (
      <ViewEditor
        initial={view}
        mktReturns={mktReturns}
        onSave={(v) => {
          onChange(v);
          setEditing(false);
        }}
        onCancel={() => setEditing(false)}
        submitLabel="Save"
      />
    );
  }

  const mktImplied = Object.entries(view.picking).reduce(
    (acc, [rf, w]) => acc + w * (mktReturns[rf] ?? 0),
    0,
  );

  return (
    <div className="bg-blue-50 border border-blue-200 rounded-lg p-3 text-sm flex items-center gap-3">
      <div className="flex-1">
        <strong>{view.name}</strong> · E[R-Rf] {(view.expected_return * 100).toFixed(1)}%{" "}
        <span className="text-slate-500">(vs {(mktImplied * 100).toFixed(1)}% mkt)</span>
        {" "}· conf {(view.confidence * 100).toFixed(0)}%
      </div>
      <button
        onClick={() => setEditing(true)}
        className="text-xs text-blue-600 hover:underline"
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
