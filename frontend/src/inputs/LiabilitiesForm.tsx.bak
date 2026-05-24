import { PercentInput } from "./PercentInput";
import { useAppStore } from "../store/store";

const RISK_FACTORS = ["MAG7", "SP493", "MSCI_EU", "MSCI_JP", "MSCI_CN", "GFI"];

export function LiabilitiesForm() {
  const liabilities = useAppStore((s) => s.inputs.liabilities);
  const setLiabilities = useAppStore((s) => s.setLiabilities);

  function addRow() {
    setLiabilities([
      ...liabilities,
      {
        name: `Liability ${liabilities.length + 1}`,
        exposure: 0.1,
        idiosyncratic_vol: 0.05,
        factor_loadings: Object.fromEntries(RISK_FACTORS.map((f) => [f, 0])),
      },
    ]);
  }

  function update(i: number, patch: Partial<(typeof liabilities)[number]>) {
    setLiabilities(liabilities.map((l, idx) => (idx === i ? { ...l, ...patch } : l)));
  }

  function setLoading(i: number, f: string, val: number) {
    setLiabilities(
      liabilities.map((l, idx) =>
        idx === i ? { ...l, factor_loadings: { ...l.factor_loadings, [f]: val } } : l,
      ),
    );
  }

  return (
    <div className="bg-white border border-slate-200 rounded-xl overflow-hidden">
      <table className="w-full text-sm">
        <thead className="bg-slate-50 text-slate-600 text-xs uppercase">
          <tr>
            <th className="text-left px-3 py-2">Name</th>
            <th className="text-left px-3 py-2">Exposure</th>
            <th className="text-left px-3 py-2">Idio vol</th>
            {RISK_FACTORS.map((f) => (
              <th key={f} className="text-left px-3 py-2">{f}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {liabilities.map((l, i) => (
            <tr key={i} className="border-t border-slate-100">
              <td className="px-3 py-2">
                <input
                  className="w-28 border border-slate-200 rounded px-1.5 py-1"
                  value={l.name}
                  onChange={(e) => update(i, { name: e.target.value })}
                />
              </td>
              <td className="px-3 py-2">
                <PercentInput
                  value={l.exposure}
                  step={1}
                  min={0}
                  max={100}
                  decimals={1}
                  className="w-16 border border-slate-200 rounded px-1.5 py-1"
                  onChange={(val) => update(i, { exposure: val })}
                />
              </td>
              <td className="px-3 py-2">
                <PercentInput
                  value={l.idiosyncratic_vol}
                  step={0.5}
                  min={0}
                  decimals={1}
                  className="w-16 border border-slate-200 rounded px-1.5 py-1"
                  onChange={(val) => update(i, { idiosyncratic_vol: val })}
                />
              </td>
              {RISK_FACTORS.map((f) => (
                <td key={f} className="px-3 py-2">
                  <input
                    type="number"
                    step="0.1"
                    className="w-14 border border-slate-200 rounded px-1.5 py-1"
                    value={l.factor_loadings[f] ?? 0}
                    onChange={(e) => setLoading(i, f, Number(e.target.value))}
                  />
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
      <button onClick={addRow} className="px-3 py-2 text-xs text-blue-600">
        + add liability
      </button>
    </div>
  );
}
