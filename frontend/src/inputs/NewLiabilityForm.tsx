import { useState } from "react";
import { useAppStore } from "../store/store";
import { LiabilityEditor } from "./LiabilityEditor";
import type { Liability } from "../store/types";

const RISK_FACTORS = ["MAG7", "SP493", "MSCI_EU", "MSCI_JP", "MSCI_CN", "GFI"];

function emptyLiability(idx: number): Liability {
  return {
    name: `Liability ${idx}`,
    kind: "liability",
    exposure: 0.1,
    idiosyncratic_vol: 0.05,
    factor_loadings: Object.fromEntries(RISK_FACTORS.map((f) => [f, 0])),
  };
}

export function NewLiabilityForm() {
  const liabilities = useAppStore((s) => s.inputs.liabilities);
  const setLiabilities = useAppStore((s) => s.setLiabilities);
  const [draft, setDraft] = useState<Liability>(() => emptyLiability(liabilities.length + 1));

  function handleAdd(l: Liability) {
    setLiabilities([...liabilities, l]);
    setDraft(emptyLiability(liabilities.length + 2));
  }

  return (
    <LiabilityEditor
      key={liabilities.length}
      initial={draft}
      onSave={handleAdd}
      onCancel={() => setDraft(emptyLiability(liabilities.length + 1))}
      submitLabel="Add"
    />
  );
}
