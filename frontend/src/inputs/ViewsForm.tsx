import { useAppStore } from "../store/store";

const RISK_FACTORS = ["MAG7", "SP493", "MSCI_EU", "MSCI_JP", "MSCI_CN", "GFI"];

export function ViewsForm() {
  const views = useAppStore((s) => s.inputs.views);
  const setViews = useAppStore((s) => s.setViews);

  function addRow() {
    setViews([
      ...views,
      {
        name: `View ${views.length + 1}`,
        picking: Object.fromEntries(RISK_FACTORS.map((f) => [f, 0])),
        expected_return: 0,
        confidence: 0.5,
      },
    ]);
  }

  function updateRow(idx: number, patch: Partial<(typeof views)[number]>) {
    setViews(views.map((v, i) => (i === idx ? { ...v, ...patch } : v)));
  }

  function updatePicking(idx: number, factor: string, val: number) {
    setViews(
      views.map((v, i) =>
        i === idx ? { ...v, picking: { ...v.picking, [factor]: val } } : v,
      ),
    );
  }

  return (
    <div className="bg-white border border-slate-200 rounded-xl overflow-hidden">
      <table className="w-full text-sm">
        <thead className="bg-slate-50 text-slate-600 text-xs uppercase">
          <tr>
            <th className="text-left px-3 py-2">Name</th>
            {RISK_FACTORS.map((f) => (
              <th key={f} className="text-left px-3 py-2">{f}</th>
            ))}
            <th className="text-left px-3 py-2">E[R-Rf]</th>
            <th className="text-left px-3 py-2">Conf</th>
          </tr>
        </thead>
        <tbody>
          {views.map((v, i) => (
            <tr key={i} className="border-t border-slate-100">
              <td className="px-3 py-2">
                <input
                  className="w-24 border border-slate-200 rounded px-1.5 py-1"
                  value={v.name}
                  onChange={(e) => updateRow(i, { name: e.target.value })}
                />
              </td>
              {RISK_FACTORS.map((f) => (
                <td key={f} className="px-3 py-2">
                  <input
                    type="number"
                    step="0.1"
                    className="w-14 border border-slate-200 rounded px-1.5 py-1"
                    value={v.picking[f] ?? 0}
                    onChange={(e) => updatePicking(i, f, Number(e.target.value))}
                  />
                </td>
              ))}
              <td className="px-3 py-2">
                <input
                  type="number"
                  step="0.01"
                  className="w-16 border border-slate-200 rounded px-1.5 py-1"
                  value={v.expected_return}
                  onChange={(e) =>
                    updateRow(i, { expected_return: Number(e.target.value) })
                  }
                />
              </td>
              <td className="px-3 py-2">
                <input
                  type="number"
                  step="0.05"
                  min="0"
                  max="1"
                  className="w-16 border border-slate-200 rounded px-1.5 py-1"
                  value={v.confidence}
                  onChange={(e) =>
                    updateRow(i, { confidence: Number(e.target.value) })
                  }
                />
              </td>
            </tr>
          ))}
        </tbody>
      </table>
      <button onClick={addRow} className="px-3 py-2 text-xs text-blue-600">
        + add row
      </button>
    </div>
  );
}
