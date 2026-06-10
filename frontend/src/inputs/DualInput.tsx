import { useState, type ReactNode } from "react";
import type { Liability, View } from "../store/types";
import { parseInput } from "./parseClient";

type Mode = "describe" | "form";

interface Props {
  kind: "views" | "liabilities";
  onParsed: (items: View[] | Liability[]) => void;
  renderForm: () => ReactNode;
}

export function DualInput({ kind, onParsed, renderForm }: Props) {
  const [mode, setMode] = useState<Mode>("describe");
  const [text, setText] = useState("");
  const [busy, setBusy] = useState(false);
  const [parseError, setParseError] = useState<string | null>(null);

  async function interpret() {
    setBusy(true);
    setParseError(null);
    try {
      const result =
        kind === "views"
          ? await parseInput("views", text)
          : await parseInput("liabilities", text);
      onParsed(result.items as View[] | Liability[]);
      setText("");
    } catch (e) {
      setParseError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="space-y-3">
      <div className="flex justify-end">
        <div className="inline-flex bg-slate-200 rounded-lg p-1 text-xs font-medium">
          <button
            className={
              "px-3 py-1.5 rounded-md " +
              (mode === "describe" ? "bg-white text-blue-600 shadow" : "text-slate-600")
            }
            onClick={() => setMode("describe")}
          >
            ✦ Describe
          </button>
          <button
            className={
              "px-3 py-1.5 rounded-md " +
              (mode === "form" ? "bg-white text-blue-600 shadow" : "text-slate-600")
            }
            onClick={() => setMode("form")}
          >
            + Form
          </button>
        </div>
      </div>

      {mode === "describe" ? (
        <div className="bg-white border border-slate-200 rounded-xl p-4 space-y-3">
          <textarea
            value={text}
            onChange={(e) => setText(e.target.value)}
            onKeyDown={(e) => {
              if ((e.metaKey || e.ctrlKey) && e.key === "Enter" && text.trim() && !busy) {
                e.preventDefault();
                interpret();
              }
            }}
            placeholder={
              kind === "views"
                ? "e.g. I think AI infrastructure will keep outperforming the broad market…"
                : "e.g. College fund $250k in 12 years; retirement $80k/yr starting in 25 years…"
            }
            className="w-full min-h-[100px] resize-none outline-none text-sm leading-6"
          />
          <div className="flex justify-between items-center border-t border-slate-100 pt-3">
            <span className="text-xs text-slate-500">
              Press <kbd className="font-semibold">Cmd+Enter</kbd> to interpret
            </span>
            <button
              onClick={interpret}
              disabled={!text.trim() || busy}
              className="bg-blue-600 text-white px-4 py-1.5 rounded-md text-xs font-semibold disabled:opacity-50"
            >
              {busy ? "Interpreting…" : "Interpret →"}
            </button>
          </div>
          {parseError && <p className="text-xs text-red-600">{parseError}</p>}
        </div>
      ) : (
        renderForm()
      )}
    </div>
  );
}
