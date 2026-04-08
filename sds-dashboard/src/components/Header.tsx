import { Box, FastForward, Clock } from "lucide-react";

interface HeaderProps {
  systemTime: string;
  onAdvanceTime: () => void;
  isAdvancing: boolean;
}

export function Header({ systemTime, onAdvanceTime, isAdvancing }: HeaderProps) {
  const dt = new Date(systemTime);
  const dateStr = dt.toLocaleDateString("ru-RU", {
    weekday: "long",
    day: "numeric",
    month: "long",
  });
  const timeStr = dt.toLocaleTimeString("ru-RU", {
    hour: "2-digit",
    minute: "2-digit",
    timeZone: "UTC",
  });

  return (
    <header className="sticky top-0 z-50 border-b border-slate-800 bg-slate-950/80 backdrop-blur-xl">
      <div className="max-w-[1600px] mx-auto px-6 py-3 flex items-center justify-between">
        {/* Left: Logo & Name */}
        <div className="flex items-center gap-5">
          <div className="flex items-center gap-2.5">
            <div className="bg-indigo-600 p-2 rounded-lg shadow-lg shadow-indigo-600/20">
              <Box className="w-5 h-5 text-white" />
            </div>
            <div>
              <h1 className="font-bold text-base leading-tight tracking-tight text-slate-50">
                SDS Dashboard
              </h1>
              <p className="text-[10px] font-semibold text-slate-500 uppercase tracking-[0.15em]">
                Smart Dispatch System
              </p>
            </div>
          </div>

          <div className="h-8 w-px bg-slate-800" />

          {/* ML Status */}
          <div className="px-3 py-1.5 bg-emerald-950/60 border border-emerald-800/40 rounded-lg flex items-center gap-2">
            <span className="relative flex h-2 w-2">
              <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-emerald-400 opacity-75" />
              <span className="relative inline-flex rounded-full h-2 w-2 bg-emerald-500" />
            </span>
            <span className="text-[11px] font-semibold text-emerald-400 uppercase tracking-widest">
              ML Engine: Online
            </span>
          </div>
        </div>

        {/* Right: Time & Simulation */}
        <div className="flex items-center gap-5">
          {/* Virtual Time Display */}
          <div className="flex flex-col items-end">
            <div className="text-sm font-medium text-slate-200 capitalize">
              {dateStr}
            </div>
            <div className="text-xs text-slate-500 flex items-center gap-1.5 mt-0.5">
              <Clock className="w-3 h-3" />
              {timeStr}
              <span className="text-[9px] px-1.5 py-0.5 bg-slate-800 rounded text-slate-500 font-mono">
                UTC
              </span>
            </div>
          </div>

          <div className="h-8 w-px bg-slate-800" />

          {/* Simulation Button */}
          <button
            onClick={onAdvanceTime}
            disabled={isAdvancing}
            className="
              flex items-center gap-2 px-4 py-2 rounded-lg text-sm font-semibold
              bg-indigo-600 hover:bg-indigo-500 active:bg-indigo-700
              text-white shadow-lg shadow-indigo-600/25
              disabled:opacity-50 disabled:cursor-not-allowed
              transition-all duration-150
              focus:outline-none focus:ring-2 focus:ring-indigo-500 focus:ring-offset-2 focus:ring-offset-slate-950
            "
          >
            <FastForward className={`w-4 h-4 ${isAdvancing ? "animate-pulse" : ""}`} />
            {isAdvancing ? "Пересчёт..." : "Симуляция: +30 мин"}
          </button>
        </div>
      </div>
    </header>
  );
}
