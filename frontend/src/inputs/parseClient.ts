import type { Liability, View } from "../store/types";

const BACKEND_URL = "";   // empty = same origin; vite proxies /parse to backend

export interface ParseResult<T> {
  items: T[];
  notes: string | null;
}

export async function parseInput(
  kind: "views",
  text: string,
): Promise<ParseResult<View>>;
export async function parseInput(
  kind: "liabilities",
  text: string,
): Promise<ParseResult<Liability>>;
export async function parseInput(
  kind: "views" | "liabilities",
  text: string,
): Promise<ParseResult<View | Liability>> {
  const res = await fetch(`${BACKEND_URL}/parse`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ kind, text }),
  });
  if (!res.ok) {
    const body = await res.json().catch(() => ({ detail: res.statusText }));
    const detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
    throw new Error(`Parse failed (${res.status}): ${detail}`);
  }
  return res.json();
}
