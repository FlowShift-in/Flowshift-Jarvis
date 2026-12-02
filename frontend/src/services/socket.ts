/**
 * IrisSocket: one persistent WebSocket for audio (binary) and events (JSON).
 * Reconnects with exponential backoff, capped at MAX_ATTEMPTS (no infinite loops); `retry()` starts over manually.
 */
import type { ServerEvent } from "../types/protocol";

export type ConnectionState = "connecting" | "open" | "reconnecting" | "failed";

const MAX_ATTEMPTS = 8;

export class IrisSocket {
  private ws: WebSocket | null = null;
  private attempts = 0;
  private timer: number | null = null;
  private pingTimer: number | null = null;
  private closedByUser = false;
  rttMs: number | null = null;

  constructor(
    private url: string,
    private onEvent: (e: ServerEvent) => void,
    private onBinary: (b: ArrayBuffer) => void,
    private onState: (s: ConnectionState, detail?: string) => void,
  ) {}

  connect() {
    this.closedByUser = false;
    this.open();
  }

  private open() {
    this.onState(this.attempts ? "reconnecting" : "connecting");
    const ws = new WebSocket(this.url);
    ws.binaryType = "arraybuffer";
    this.ws = ws;
    ws.onopen = () => {
      this.attempts = 0;
      this.onState("open");
      this.pingTimer = window.setInterval(() => this.send({ type: "ping", t: performance.now() }), 10000);
    };
    ws.onmessage = (m) => {
      if (typeof m.data === "string") {
        let ev: ServerEvent;
        try {
          ev = JSON.parse(m.data);
        } catch {
          return;
        }
        if (ev.type === "pong" && typeof ev.t === "number") this.rttMs = performance.now() - (ev.t as number);
        this.onEvent(ev);
      } else {
        this.onBinary(m.data as ArrayBuffer);
      }
    };
    ws.onclose = (ev) => {
      if (this.pingTimer) window.clearInterval(this.pingTimer);
      this.ws = null;
      if (this.closedByUser) return;
      if (ev.code === 4403) {
        this.onState("failed", "This page's origin is not allowed by the Iris backend (ALLOWED_ORIGINS).");
        return;
      }
      this.attempts++;
      if (this.attempts > MAX_ATTEMPTS) {
        this.onState("failed", "Lost connection to the Iris backend.");
        return;
      }
      const delay = Math.min(8000, 300 * 2 ** (this.attempts - 1));
      this.onState("reconnecting");
      this.timer = window.setTimeout(() => this.open(), delay);
    };
  }

  get isOpen() {
    return this.ws?.readyState === WebSocket.OPEN;
  }

  send(obj: object) {
    if (this.isOpen) this.ws!.send(JSON.stringify(obj));
  }

  sendBinary(buf: ArrayBuffer) {
    if (this.isOpen && this.ws!.bufferedAmount < 256 * 1024) this.ws!.send(buf);
  }

  retry() {
    this.attempts = 0;
    if (this.timer) window.clearTimeout(this.timer);
    if (!this.ws) this.open();
  }

  close() {
    this.closedByUser = true;
    if (this.timer) window.clearTimeout(this.timer);
    if (this.pingTimer) window.clearInterval(this.pingTimer);
    this.ws?.close();
  }
}
