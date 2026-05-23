import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { parseInput } from "./parseClient";

beforeEach(() => {
  globalThis.fetch = vi.fn();
});

afterEach(() => {
  vi.restoreAllMocks();
});

describe("parseInput", () => {
  it("posts to /parse with kind + text and returns items", async () => {
    (globalThis.fetch as ReturnType<typeof vi.fn>).mockResolvedValue({
      ok: true,
      json: async () => ({
        items: [
          { name: "v1", picking: { MAG7: 1 }, expected_return: 0.05, confidence: 0.6 },
        ],
        notes: null,
      }),
    });

    const result = await parseInput("views", "MAG7 will rip");

    expect(globalThis.fetch).toHaveBeenCalledTimes(1);
    const [url, init] = (globalThis.fetch as ReturnType<typeof vi.fn>).mock.calls[0];
    expect(url).toBe("http://localhost:8000/parse");
    expect(init.method).toBe("POST");
    expect(init.headers).toEqual({ "Content-Type": "application/json" });
    expect(JSON.parse(init.body)).toEqual({ kind: "views", text: "MAG7 will rip" });
    expect(result.items).toHaveLength(1);
  });

  it("throws with status code and detail on non-2xx", async () => {
    (globalThis.fetch as ReturnType<typeof vi.fn>).mockResolvedValue({
      ok: false,
      status: 422,
      json: async () => ({ detail: "bad input" }),
    });

    await expect(parseInput("views", "garbage")).rejects.toThrow(
      /Parse failed \(422\): bad input/,
    );
  });

  it("throws cleanly when error body is unparseable", async () => {
    (globalThis.fetch as ReturnType<typeof vi.fn>).mockResolvedValue({
      ok: false,
      status: 500,
      statusText: "Internal Server Error",
      json: async () => {
        throw new Error("not json");
      },
    });

    await expect(parseInput("views", "x")).rejects.toThrow(
      /Parse failed \(500\): Internal Server Error/,
    );
  });
});
