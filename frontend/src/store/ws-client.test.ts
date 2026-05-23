import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { createWsClient } from "./ws-client";

class MockWebSocket {
  static last: MockWebSocket | null = null;
  static OPEN = 1;
  url: string;
  onmessage: ((ev: MessageEvent) => void) | null = null;
  onclose: ((ev: CloseEvent) => void) | null = null;
  onopen: ((ev: Event) => void) | null = null;
  sentMessages: string[] = [];
  readyState = 1; // OPEN

  constructor(url: string) {
    this.url = url;
    MockWebSocket.last = this;
    setTimeout(() => this.onopen?.(new Event("open")), 0);
  }
  send(data: string) {
    this.sentMessages.push(data);
  }
  close() {
    this.readyState = 3;
    this.onclose?.(new CloseEvent("close"));
  }
}

beforeEach(() => {
  vi.useFakeTimers();
  (globalThis as unknown as { WebSocket: typeof MockWebSocket }).WebSocket =
    MockWebSocket as unknown as typeof WebSocket;
});

afterEach(() => {
  vi.useRealTimers();
});

describe("ws-client", () => {
  it("sends state on connect", async () => {
    const onOutputs = vi.fn();
    const onError = vi.fn();
    const client = createWsClient("ws://test", onOutputs, onError);
    client.send({ views: [], liabilities: [], allow_shorting: false, tau: 0.01, delta: 2.5 });

    await vi.runAllTimersAsync();
    const ws = MockWebSocket.last!;
    expect(ws.sentMessages).toHaveLength(1);
    expect(JSON.parse(ws.sentMessages[0])).toMatchObject({ views: [], liabilities: [] });
  });

  it("delivers outputs via callback", async () => {
    const onOutputs = vi.fn();
    createWsClient("ws://test", onOutputs, vi.fn());
    await vi.runAllTimersAsync();

    const ws = MockWebSocket.last!;
    ws.onmessage?.(
      new MessageEvent("message", {
        data: JSON.stringify({
          mkt_returns: {},
          bl_returns: {},
          no_liability_weights: {},
          recommended_weights: {},
          metrics: { expected_return: 0, expected_risk: 0, shortfall_flag: "low" },
        }),
      }),
    );
    expect(onOutputs).toHaveBeenCalled();
  });

  it("calls onError for error envelopes", async () => {
    const onOutputs = vi.fn();
    const onError = vi.fn();
    createWsClient("ws://test", onOutputs, onError);
    await vi.runAllTimersAsync();

    const ws = MockWebSocket.last!;
    ws.onmessage?.(new MessageEvent("message", { data: JSON.stringify({ error: "bad" }) }));
    expect(onError).toHaveBeenCalledWith("bad");
  });
});
