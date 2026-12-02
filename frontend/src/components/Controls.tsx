import { motion } from "framer-motion";
import { Loader2, Mic, MicOff, Power, Settings2 } from "lucide-react";

export function Controls({ active, starting, muted, disabled, onStart, onStop, onMute, onSettings }: {
  active: boolean; starting: boolean; muted: boolean; disabled: boolean;
  onStart: () => void; onStop: () => void; onMute: () => void; onSettings: () => void;
}) {
  return (
    <div className="flex items-center justify-center gap-4">
      <RoundButton label={muted ? "Unmute microphone" : "Mute microphone"} onClick={onMute} disabled={!active} active={muted}>
        {muted ? <MicOff size={18} strokeWidth={1.6} /> : <Mic size={18} strokeWidth={1.6} />}
      </RoundButton>
      <motion.button
        whileTap={{ scale: 0.97 }}
        onClick={active ? onStop : onStart}
        disabled={disabled || starting}
        aria-label={active ? "Stop session" : "Start session"}
        className={`group relative flex h-14 min-w-[188px] items-center justify-center gap-2.5 rounded-full px-7 text-[14px] font-medium tracking-wide transition disabled:cursor-not-allowed disabled:opacity-40 ${
          active ? "glass text-ink hover:border-err/40" : "bg-cyan text-void shadow-[0_0_40px_-8px_rgb(0_217_255/0.7)] hover:bg-cyan-2"
        }`}
      >
        {starting ? <Loader2 size={17} className="animate-spin" /> : <Power size={16} strokeWidth={2} className={active ? "text-err" : ""} />}
        {starting ? "Starting" : active ? "Stop Session" : "Start Session"}
      </motion.button>
      <RoundButton label="Settings" onClick={onSettings}>
        <Settings2 size={18} strokeWidth={1.6} />
      </RoundButton>
    </div>
  );
}

function RoundButton({ children, label, onClick, disabled, active }: { children: React.ReactNode; label: string; onClick: () => void; disabled?: boolean; active?: boolean }) {
  return (
    <motion.button
      whileTap={{ scale: 0.94 }}
      onClick={onClick}
      disabled={disabled}
      aria-label={label}
      aria-pressed={active}
      title={label}
      className={`glass grid h-12 w-12 place-items-center rounded-full transition disabled:cursor-not-allowed disabled:opacity-35 ${
        active ? "border-err/40 text-err" : "text-mute hover:text-ink"
      }`}
    >
      {children}
    </motion.button>
  );
}
