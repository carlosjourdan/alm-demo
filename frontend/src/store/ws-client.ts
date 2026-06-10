import type { AppStateInputs, Outputs } from "./types";

export interface WsClient {
  send: (state: AppStateInputs) => void;
  close: () => void;
}

interface MessageEnvelope {
  error?: string;
  detail?: unknown;
}

export function createWsClient(
  url: string,
  onOutputs: (out: Outputs) => void,
  onError: (msg: string) => void,
): WsClient {
  let ws: WebSocket | null = null;
  let pending: AppStateInputs | null = null;
  let reconnectDelay = 200;
  let sendDebounce: ReturnType<typeof setTimeout> | null = null;

  function connect() {
    ws = new WebSocket(url);

    ws.onopen = () => {
      reconnectDelay = 200;
      if (pending) flush();
    };
    ws.onmessage = (ev) => {
      try {
        const data = JSON.parse(ev.data as string) as Outputs & MessageEnvelope;
        if (data.error) {
          onError(data.error);
          return;
        }
        onOutputs(data as Outputs);
      } catch {
        onError("invalid message from server");
      }
    };
    ws.onclose = () => {
      ws = null;
      setTimeout(connect, reconnectDelay);
      reconnectDelay = Math.min(reconnectDelay * 2, 5000);
    };
  }

  function flush() {
    if (pending && ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify(pending));
      pending = null;
    }
  }

  connect();

  return {
    send(state) {
      pending = state;
      if (sendDebounce) clearTimeout(sendDebounce);
      sendDebounce = setTimeout(flush, 100);
    },
    close() {
      if (sendDebounce) clearTimeout(sendDebounce);
      ws?.close();
    },
  };
}
