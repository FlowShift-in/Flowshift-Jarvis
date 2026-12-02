import { Settings2 } from "lucide-react";
import type { ConnectionState } from "../services/socket";

const LABEL: Record<ConnectionState, string> = {
  connecting: "Connecting",
  open: "Connected",
  reconnecting: "Reconnecting",
  failed: "Offline",
};

export function Header({ connection, llmModel, onSettings }: { connection: ConnectionState; llmModel: string | null; onSettings: () => void }) {
  const tone = connection === "open" ? "bg-ok" : connection === "failed" ? "bg-err" : "bg-cyan-2 animate-pulse";
  return (
    <header className="relative z-20 flex items-center justify-between px-5 pt-5 sm:px-8 sm:pt-6">
      <div className="flex items-baseline gap-2 select-none">
        <span className="font-display text-[15px] font-light tracking-[0.42em] text-ink">IRIS</span>
        <span className="text-[10px] font-medium tracking-[0.3em] text-cyan/80">AI</span>
      </div>
      <div className="flex items-center gap-3">
        <div className="glass flex h-8 items-center gap-2 rounded-full px-3 text-[11px] text-mute" title={llmModel ? `Gemini model: ${llmModel}` : undefined}>
          <span className={`h-1.5 w-1.5 rounded-full ${tone}`} />
          <span className="hidden sm:inline">{LABEL[connection]}</span>
        </div>
        <button onClick={onSettings} aria-label="Settings" className="glass grid h-8 w-8 place-items-center rounded-full text-mute transition hover:text-ink">
          <Settings2 size={15} strokeWidth={1.6} />
        </button>
      </div>
    </header>
  );
}
