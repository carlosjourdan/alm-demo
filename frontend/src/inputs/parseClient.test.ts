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
    expect(globalThis.fetch).toHaveBeenCalledWith(
      "http://localhost:8000/parse",
      expect.objectContaining({ method: "POST" }),
    );
    expect(result.items).toHaveLength(1);
  });

  it("throws on non-2xx", async () => {
    (globalThis.fetch as ReturnType<typeof vi.fn>).mockResolvedValue({
      ok: false,
      status: 422,
      json: async () => ({ detail: "bad input" }),
    });

    await expect(parseInput("views", "garbage")).rejects.toThrow();
  });
});
