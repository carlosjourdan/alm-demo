interface Props {
  label: string;
  metrics: { expected_return: number; asset_volatility: number; net_volatility: number };
  netHighlight?: "good" | "bad" | "neutral";
  showNet?: boolean;
}

export function MetricBlock({ label, metrics, netHighlight = "neutral", showNet = true }: Props) {
  const netColor =
    netHighlight === "good" ? "text-green-700"
    : netHighlight === "bad" ? "text-red-600"
    : "text-slate-700";
  return (
    <div className="bg-white border border-slate-200 rounded-md p-3 text-xs space-y-1">
      <div className="text-[10px] uppercase tracking-wide text-slate-500">{label}</div>
      <div className="flex justify-between"><span className="text-slate-500">E[R]</span><span className="font-semibold tabular-nums">{(metrics.expected_return * 100).toFixed(2)}%</span></div>
      <div className="flex justify-between"><span className="text-slate-500">σ assets</span><span className="font-semibold tabular-nums">{(metrics.asset_volatility * 100).toFixed(2)}%</span></div>
      {showNet && (
        <div className="flex justify-between border-t border-slate-100 pt-1"><span className="text-slate-500">σ net of liab.</span><span className={`font-bold tabular-nums ${netColor}`}>{(metrics.net_volatility * 100).toFixed(2)}%</span></div>
      )}
    </div>
  );
}
