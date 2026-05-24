import { useEffect, useRef } from "react";
import { StepIndicator } from "./stops/StepIndicator";
import { Stop1Views } from "./stops/Stop1Views";
import { Stop2Returns } from "./stops/Stop2Returns";
import { Stop3NoLiability } from "./stops/Stop3NoLiability";
import { Stop4Liabilities } from "./stops/Stop4Liabilities";
import { Stop5Recommended } from "./stops/Stop5Recommended";
import { useAppStore } from "./store/store";
import { createWsClient, type WsClient } from "./store/ws-client";

export default function App() {
  const inputs = useAppStore((s) => s.inputs);
  const setOutputs = useAppStore((s) => s.setOutputs);
  const setError = useAppStore((s) => s.setError);
  const currentStep = useAppStore((s) => s.currentStep);
  const lastError = useAppStore((s) => s.lastError);
  const wsRef = useRef<WsClient | null>(null);

  useEffect(() => {
    wsRef.current = createWsClient(
      `${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws`,
      setOutputs,
      setError,
    );
    return () => wsRef.current?.close();
  }, [setOutputs, setError]);

  useEffect(() => {
    wsRef.current?.send(inputs);
  }, [inputs]);

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900">
      <StepIndicator />
      <main className="max-w-4xl mx-auto px-6 py-10 space-y-16">
        {lastError && (
          <div className="bg-red-50 border border-red-300 rounded-md px-4 py-3 text-sm text-red-800 flex items-center justify-between">
            <span><strong>Compute failed:</strong> {lastError}. Outputs may be stale until you adjust inputs.</span>
            <button
              onClick={() => useAppStore.getState().setError(null)}
              className="text-red-600 hover:text-red-800 ml-3"
            >
              ✕
            </button>
          </div>
        )}
        <h1 className="text-2xl font-bold">Portfolio recommender</h1>
        <Stop1Views />
        {(currentStep >= 2 || inputs.views.length > 0) && <Stop2Returns />}
        {currentStep >= 3 && <Stop3NoLiability />}
        {currentStep >= 4 && <Stop4Liabilities />}
        {currentStep >= 5 && <Stop5Recommended />}
      </main>
    </div>
  );
}
