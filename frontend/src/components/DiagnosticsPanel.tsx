import { AnimatePresence, motion } from "framer-motion";
import { Activity, ChevronDown } from "lucide-react";
import { useState } from "react";
import type { ConnectionState } from "../services/socket";
import type { Flags, IrisState, MetricsSummary, SystemStatus } from "../types/protocol";

const ms = (v: number | null | undefined) => (v == null ? "—" : `${Math.round(v)} ms`);

export function DiagnosticsPanel({ metrics, flags, state, connection, system, client }: {
  metrics: MetricsSummary | null; flags: Flags; state: IrisState; connection: ConnectionState; system: SystemStatus | null;
  client: { underruns: number; droppedChunks: number; bufferedMs: number; rttMs: number | null };
}) {
  const [open, setOpen] = useState(false);
  const last = metrics?.last_turn ?? null;
  const vad = flags.user_speaking ? "speech" : state === "LISTENING" ? "silence" : state === "MUTED" ? "muted" : "idle";
  const rows: [string, string, string?][] = [
    ["End-to-end (speech end → audible)", ms(metrics?.e2e_ms.last), metrics?.e2e_ms.median != null ? `median ${ms(metrics.e2e_ms.median)} · p90 ${ms(metrics.e2e_ms.p90)} · n=${metrics.e2e_ms.n}` : undefined],
    ["End-of-turn event → audible", ms(last?.event_to_audio_ms as number | null), metrics?.event_to_audio_ms.median != null ? `median ${ms(metrics.event_to_audio_ms.median)}` : undefined],
    ["STT final transcript", ms(metrics?.stt_final_ms.last), last?.stt_final_ms === 0 ? "pause snapshot reused" : metrics?.stt_partial_pass_ms.median != null ? `stream pass median ${ms(metrics.stt_partial_pass_ms.median)}` : undefined],
    ["Endpoint wait (silence)", ms(last?.endpoint_delay_ms as number | null)],
    ["Gemini first token", ms(metrics?.llm_ttft_ms.last), metrics?.llm_ttft_ms.median != null ? `median ${ms(metrics.llm_ttft_ms.median)}` : undefined],
    ["Speculative head start", ms(last?.head_start_ms as number | null)],
    ["TTS first phrase", ms(metrics?.tts_first_ms.last), metrics?.tts_rtf.median != null ? `RTF ${metrics.tts_rtf.median.toFixed(3)}` : undefined],
    ["Playback buffer", ms(client.bufferedMs), `underruns ${client.underruns} · dropped ${client.droppedChunks}`],
    ["VAD", vad],
    ["Connection", connection, client.rttMs != null ? `RTT ${client.rttMs.toFixed(1)} ms` : undefined],
    ["Speculation hit rate", metrics?.speculation.hit_rate != null ? `${Math.round(metrics.speculation.hit_rate * 100)}%` : "—",
      metrics ? `${metrics.speculation.hits} hit · ${metrics.speculation.cancelled} cancelled · ${metrics.llm_requests} requests` : undefined],
    ["Interrupted responses", String(metrics?.interruptions ?? 0), metrics?.interruption_ms.last != null ? `stop latency ${ms(metrics.interruption_ms.last)}` : undefined],
    ["Turn merges (continuations)", String(metrics?.continuations ?? 0)],
  ];
  return (
    <div className="fixed bottom-3 left-3 z-20 sm:bottom-6 sm:left-6">
      <button onClick={() => setOpen((o) => !o)} className="glass flex h-9 items-center gap-2 rounded-full px-3.5 text-[12px] text-mute transition hover:text-ink" aria-expanded={open}>
        <Activity size={14} strokeWidth={1.6} />
        <span>Diagnostics</span>
        {metrics?.e2e_ms.last != null && <span className="tabular-nums text-cyan-2">{Math.round(metrics.e2e_ms.last)} ms</span>}
        <ChevronDown size={13} className={`transition ${open ? "rotate-180" : ""}`} />
      </button>
      <AnimatePresence>
        {open && (
          <motion.div initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, y: 8 }} transition={{ duration: 0.18 }}
            className="glass scroll-thin absolute bottom-11 left-0 max-h-[70vh] w-[min(92vw,360px)] overflow-y-auto rounded-2xl p-4">
            <div className="mb-2 text-[10px] tracking-[0.22em] text-mute uppercase">Measured, not estimated</div>
            <dl className="space-y-2">
              {rows.map(([k, v, sub]) => (
                <div key={k} className="flex items-baseline justify-between gap-3 text-[12px]">
                  <dt className="text-mute">{k}{sub && <div className="text-[10.5px] text-mute/60">{sub}</div>}</dt>
                  <dd className="shrink-0 tabular-nums text-ink">{v}</dd>
                </div>
              ))}
            </dl>
            {system && (
              <div className="mt-3 border-t hairline pt-3 text-[10.5px] leading-relaxed text-mute/70">
                STT {system.models.stt.id} ({system.models.stt.engine ?? "—"}) · TTS {system.models.tts.id} v{system.models.tts.version} · LLM {system.models.llm.model ?? "—"}
                <div className="mt-1">Audible time uses the browser's output-latency estimate; hardware input latency is not exposed by browsers.</div>
              </div>
            )}
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
}
