import { AnimatePresence, motion } from "framer-motion";
import { X } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { Controls } from "./components/Controls";
import { ConversationPanel, ConversationToggle } from "./components/ConversationPanel";
import { DiagnosticsPanel } from "./components/DiagnosticsPanel";
import { Header } from "./components/Header";
import { SettingsPanel } from "./components/SettingsPanel";
import { StatusBlock } from "./components/StatusBlock";
import { useIris } from "./hooks/useIris";
import { useSettings } from "./hooks/useSettings";
import { ToolPopup } from "./tool-calling/ToolPopup";
import { NeuralOrb } from "./visualization/NeuralOrb";

export default function App() {
  const { settings, update } = useSettings();
  const iris = useIris(settings);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [chatOpen, setChatOpen] = useState(false);
  const levels = useRef({ mic: () => iris.audioRef.current?.micLevel ?? 0, out: () => iris.audioRef.current?.outLevel ?? 0 });

  useEffect(() => {
    if (!iris.notice) return;
    const t = window.setTimeout(iris.dismissNotice, iris.notice.kind === "error" ? 9000 : 4000);
    return () => window.clearTimeout(t);
  }, [iris.notice, iris.dismissNotice]);

  const canStart = iris.connection === "open" && !!iris.system?.ready;

  return (
    <div className="ambient relative flex h-full flex-col">
      <Header connection={iris.connection} llmModel={iris.system?.models.llm.model ?? null} onSettings={() => setSettingsOpen(true)} />

      <main className="scroll-thin relative z-10 min-h-0 flex-1 overflow-y-auto px-4">
       <div className="flex min-h-full flex-col items-center justify-center pb-16 pt-2">
        <div className={`relative aspect-square shrink-0 transition-[width] duration-500 ${iris.system && !iris.system.ready ? "w-[min(60vw,30vh,360px)]" : "w-[min(80vw,50vh,600px)]"}`}>
          <NeuralOrb state={iris.displayState} levels={levels} />
        </div>
        <div className="mt-1 w-full">
          <StatusBlock state={iris.displayState} flags={iris.flags} live={iris.live} system={iris.system} onRetryLlm={iris.retryLlm} />
        </div>
        <div className="mt-5">
          <Controls
            active={iris.sessionActive}
            starting={iris.starting}
            muted={iris.muted}
            disabled={!canStart && !iris.sessionActive}
            onStart={iris.start}
            onStop={iris.stop}
            onMute={iris.toggleMute}
            onSettings={() => setSettingsOpen(true)}
          />
        </div>
        <p className="mt-5 max-w-md text-center text-[11px] leading-relaxed text-mute/55">
          Speech is processed on this device. Conversation uses Google Gemini. Tool requests send the search terms to their providers.
        </p>
       </div>
      </main>

      {!chatOpen && (
        <div className="fixed bottom-3 right-3 z-20 sm:bottom-6 sm:right-6">
          <ConversationToggle count={iris.messages.length} onClick={() => setChatOpen(true)} />
        </div>
      )}
      <ConversationPanel open={chatOpen} onClose={() => setChatOpen(false)} messages={iris.messages} live={iris.live} />
      {settings.diagnostics && (
        <DiagnosticsPanel metrics={iris.metrics} flags={iris.flags} state={iris.displayState} connection={iris.connection} system={iris.system} client={iris.clientStats} />
      )}
      <SettingsPanel open={settingsOpen} onClose={() => setSettingsOpen(false)} settings={settings} update={update} onClear={iris.clearConversation} sessionActive={iris.sessionActive} />
      {iris.toolPanel && <ToolPopup key={iris.toolPanel.gen_id} panel={iris.toolPanel} onClose={iris.dismissTool} />}

      <AnimatePresence>
        {iris.notice && (
          <motion.div key={iris.notice.id} role="alert" initial={{ opacity: 0, y: -10 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, y: -10 }}
            className={`glass fixed left-1/2 top-16 z-[60] flex w-[min(92vw,480px)] -translate-x-1/2 items-start gap-3 rounded-2xl px-4 py-3 text-[13px] ${iris.notice.kind === "error" ? "border-err/30 text-ink" : "text-ink"}`}>
            <span className={`mt-1.5 h-1.5 w-1.5 shrink-0 rounded-full ${iris.notice.kind === "error" ? "bg-err" : "bg-cyan"}`} />
            <span className="flex-1">{iris.notice.text}</span>
            <button onClick={iris.dismissNotice} aria-label="Dismiss" className="text-mute hover:text-ink"><X size={14} /></button>
          </motion.div>
        )}
      </AnimatePresence>
      {iris.connection === "failed" && (
        <div className="fixed bottom-20 left-1/2 z-30 -translate-x-1/2">
          <button onClick={iris.retryConnection} className="glass rounded-full px-4 py-2 text-[12px] text-cyan-2">Reconnect</button>
        </div>
      )}
    </div>
  );
}
