import { AnimatePresence, motion } from "framer-motion";
import { MessageSquareText, X } from "lucide-react";
import { useEffect, useRef } from "react";
import type { LiveTranscript } from "../hooks/useIris";
import type { ChatMessage } from "../types/protocol";

export function ConversationToggle({ count, onClick }: { count: number; onClick: () => void }) {
  return (
    <button onClick={onClick} className="glass flex h-9 items-center gap-2 rounded-full px-3.5 text-[12px] text-mute transition hover:text-ink" aria-label="Open conversation">
      <MessageSquareText size={14} strokeWidth={1.6} />
      <span>Conversation</span>
      {count > 0 && <span className="rounded-full bg-cyan/15 px-1.5 text-[10px] tabular-nums text-cyan-2">{count}</span>}
    </button>
  );
}

export function ConversationPanel({ open, onClose, messages, live }: { open: boolean; onClose: () => void; messages: ChatMessage[]; live: LiveTranscript | null }) {
  const end = useRef<HTMLDivElement>(null);
  useEffect(() => {
    end.current?.scrollIntoView({ block: "end" });
  }, [messages, live]);
  return (
    <AnimatePresence>
      {open && (
        <motion.aside
          initial={{ opacity: 0, x: 24 }} animate={{ opacity: 1, x: 0 }} exit={{ opacity: 0, x: 24 }} transition={{ type: "spring", stiffness: 380, damping: 36 }}
          className="glass fixed inset-x-3 bottom-3 top-[38%] z-30 flex flex-col rounded-3xl sm:inset-x-auto sm:bottom-6 sm:right-6 sm:top-20 sm:w-[380px]"
          aria-label="Conversation"
        >
          <div className="flex items-center justify-between border-b hairline px-5 py-3.5">
            <span className="text-[12px] tracking-[0.18em] text-mute uppercase">Conversation</span>
            <button onClick={onClose} aria-label="Close conversation" className="text-mute transition hover:text-ink"><X size={16} /></button>
          </div>
          <div className="scroll-thin flex-1 space-y-3 overflow-y-auto px-5 py-4">
            {messages.length === 0 && !live && <p className="pt-8 text-center text-[13px] text-mute/70">Start a session and speak. Your words and Iris's replies appear here.</p>}
            {messages.map((m) => <Bubble key={m.id} m={m} />)}
            {live && (live.stable || live.unstable || live.prefix) && (
              <div className="flex justify-end">
                <div className="max-w-[85%] rounded-2xl rounded-br-md border border-dashed border-cyan/25 px-3.5 py-2 text-[13.5px] leading-relaxed text-ink/80">
                  {[live.prefix, live.stable].filter(Boolean).join(" ")}
                  {live.unstable && <span className="italic text-mute"> {live.unstable}</span>}
                  <span className="ml-1 inline-block h-3 w-[2px] translate-y-[2px] animate-pulse bg-cyan/70" />
                </div>
              </div>
            )}
            <div ref={end} />
          </div>
        </motion.aside>
      )}
    </AnimatePresence>
  );
}

function Bubble({ m }: { m: ChatMessage }) {
  if (m.role === "user") {
    return (
      <div className="flex justify-end">
        <div className="max-w-[85%] rounded-2xl rounded-br-md bg-surface px-3.5 py-2 text-[13.5px] leading-relaxed text-ink" lang={m.language === "hi" ? "hi" : undefined}>{m.text}</div>
      </div>
    );
  }
  return (
    <div className="flex justify-start">
      <div className="max-w-[90%] text-[13.5px] leading-relaxed">
        <div className="mb-1 text-[10px] tracking-[0.25em] text-cyan/70">IRIS</div>
        <p className={m.status === "error" ? "text-err/90" : "text-ink/90"}>
          {m.text || (m.status === "streaming" ? "" : "…")}
          {m.status === "streaming" && <span className="ml-0.5 inline-block h-3 w-[2px] translate-y-[2px] animate-pulse bg-cyan/70" />}
          {m.status === "interrupted" && <span className="ml-1 text-[11px] text-mute">— interrupted</span>}
        </p>
      </div>
    </div>
  );
}
