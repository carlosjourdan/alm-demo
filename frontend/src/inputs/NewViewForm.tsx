import { useState } from "react";
import { useAppStore } from "../store/store";
import { ViewEditor } from "./ViewEditor";
import type { View } from "../store/types";

const RISK_FACTORS = ["MAG7", "SP493", "MSCI_EU", "MSCI_JP", "MSCI_CN", "GFI"];

function emptyView(idx: number): View {
  return {
    name: `View ${idx}`,
    picking: Object.fromEntries(RISK_FACTORS.map((f) => [f, 0])),
    expected_return: 0,
    confidence: 0.5,
  };
}

interface Props {
  mktReturns: Record<string, number>;
}

export function NewViewForm({ mktReturns }: Props) {
  const views = useAppStore((s) => s.inputs.views);
  const setViews = useAppStore((s) => s.setViews);
  const [draft, setDraft] = useState<View>(() => emptyView(views.length + 1));

  function handleAdd(v: View) {
    setViews([...views, v]);
    setDraft(emptyView(views.length + 2));
  }

  return (
    <ViewEditor
      key={views.length}
      initial={draft}
      mktReturns={mktReturns}
      onSave={handleAdd}
      onCancel={() => setDraft(emptyView(views.length + 1))}
      submitLabel="Add"
    />
  );
}
