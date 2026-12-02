export type IrisState =
  | "OFFLINE" | "INITIALIZING" | "READY" | "LISTENING" | "PROCESSING" | "SPEAKING" | "INTERRUPTED" | "MUTED" | "ERROR";

export interface InitStep { key: string; label: string; status: "pending" | "running" | "done" | "error"; detail: string; ms: number | null }

export interface SystemStatus {
  ready: boolean;
  local_ready: boolean;
  finished: boolean;
  error: { step: string; message: string } | null;
  steps: InitStep[];
  models: {
    stt: { id: string; file: string; engine: string | null };
    tts: { id: string; version: string; package: string | null; revision: string | null };
    llm: { model: string | null };
  };
}

export interface Flags { user_speaking: boolean; stt: boolean; llm: boolean; tts: boolean; speculating: boolean }

export interface Pct { median: number | null; p90?: number | null; p95?: number | null; n?: number; last?: number | null }

export interface MetricsSummary {
  turns: number;
  e2e_ms: Pct;
  event_to_audio_ms: Pct;
  llm_ttft_ms: Pct;
  tts_first_ms: Pct;
  tts_rtf: Pct;
  stt_final_ms: Pct;
  stt_partial_pass_ms: Pct;
  speculation: { started: number; hits: number; cancelled: number; hit_rate: number | null };
  llm_requests: number;
  llm_speculative_requests: number;
  interruptions: number;
  continuations: number;
  interruption_ms: Pct;
  underruns: number;
  last_turn: Record<string, number | boolean | null> | null;
}

export interface SessionConfig {
  voice: "af_heart" | "bf_isabella";
  speed: number;
  language: "auto" | "en";
  vad_sensitivity: "low" | "medium" | "high";
  speculative: boolean;
}

export interface ServerEvent {
  type: string;
  session_id?: string;
  turn_id?: number;
  gen_id?: number;
  revision?: number;
  seq?: number;
  [k: string]: unknown;
}

export interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  text: string;
  turnId: number;
  genId?: number;
  status: "final" | "streaming" | "interrupted" | "error";
  language?: string;
}
