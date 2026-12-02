import { AnimatePresence, motion } from "framer-motion";
import { AlertTriangle, Check, Loader2, RotateCw } from "lucide-react";
import type { LiveTranscript } from "../hooks/useIris";
import type { Flags, IrisState, SystemStatus } from "../types/protocol";

const STATUS: Record<IrisState, string> = {
  OFFLINE: "Offline",
  INITIALIZING: "Initializing",
  READY: "Ready",
  LISTENING: "Listening",
  PROCESSING: "Thinking",
  SPEAKING: "Speaking",
  INTERRUPTED: "Interrupted",
  MUTED: "Microphone muted",
  ERROR: "Needs attention",
};

export function statusText(state: IrisState, flags: Flags): string {
  if (state === "LISTENING" && flags.user_speaking) return "Hearing you";
  if (state === "LISTENING" && flags.speculating) return "Listening · thinking ahead";
  return STATUS[state];
}

export function StatusBlock({ state, flags, live, system, onRetryLlm }: {
  state: IrisState; flags: Flags; live: LiveTranscript | null; system: SystemStatus | null; onRetryLlm: () => void;
}) {
  const showInit = system && !system.ready;
  const liveText = live ? [live.prefix, live.stable].filter(Boolean).join(" ") : "";
  return (
    <div className="flex flex-col items-center text-center">
      <h1 className="font-display text-[34px] font-extralight tracking-[0.5em] text-ink sm:text-[40px]" style={{ marginRight: "-0.5em" }}>IRIS</h1>
      <p className="mt-1 text-[13px] text-mute">Your intelligent assistant.</p>
      <div className="mt-4 flex h-6 items-center gap-2 text-[12px] tracking-wide">
        <span className={`h-1 w-1 rounded-full ${state === "ERROR" ? "bg-err" : state === "MUTED" || state === "OFFLINE" ? "bg-mute" : "bg-cyan"}`} />
        <AnimatePresence mode="wait">
          <motion.span key={statusText(state, flags)} initial={{ opacity: 0, y: 3 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, y: -3 }} transition={{ duration: 0.18 }}
            className={state === "ERROR" ? "text-err" : "text-cyan-2/90"}>
            {statusText(state, flags)}
          </motion.span>
        </AnimatePresence>
      </div>
      <div className="mt-2 h-12 w-full max-w-xl px-4">
        <AnimatePresence>
          {live && (liveText || live.unstable) && (
            <motion.p initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} className="line-clamp-2 text-[15px] leading-snug text-ink/90" aria-live="polite">
              {liveText}
              {live.unstable && <span className="text-mute/80 italic"> {live.unstable}</span>}
            </motion.p>
          )}
        </AnimatePresence>
      </div>
      {showInit && <InitSteps system={system} onRetryLlm={onRetryLlm} />}
    </div>
  );
}

function InitSteps({ system, onRetryLlm }: { system: SystemStatus; onRetryLlm: () => void }) {
  return (
    <div className="glass mt-1 w-full max-w-md rounded-2xl px-4 py-3 text-left">
      <ul className="space-y-1.5">
        {system.steps.map((s) => (
          <li key={s.key} className="flex items-start gap-2.5 text-[12px]">
            <span className="mt-[1px] w-3.5 shrink-0">
              {s.status === "done" && <Check size={13} className="text-ok" />}
              {s.status === "running" && <Loader2 size={13} className="animate-spin text-cyan" />}
              {s.status === "error" && <AlertTriangle size={13} className="text-err" />}
              {s.status === "pending" && <span className="block h-1 w-1 translate-x-1 translate-y-1.5 rounded-full bg-mute/50" />}
            </span>
            <span className="min-w-0 flex-1">
              <span className={s.status === "pending" ? "text-mute/60" : "text-ink/85"}>{s.label}</span>
              {s.ms != null && s.status === "done" && <span className="ml-2 text-mute/60 tabular-nums">{Math.round(s.ms)} ms</span>}
              {s.status === "error" && <span className="mt-0.5 block text-err/90">{s.detail}</span>}
            </span>
          </li>
        ))}
      </ul>
      {system.error?.step === "llm" && (
        <button onClick={onRetryLlm} className="mt-3 inline-flex items-center gap-1.5 rounded-full border border-cyan/30 px-3 py-1 text-[11px] text-cyan-2 transition hover:bg-cyan/10">
          <RotateCw size={12} /> Retry Gemini connection
        </button>
      )}
    </div>
  );
}
