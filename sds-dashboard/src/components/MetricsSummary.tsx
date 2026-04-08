import { Truck, Activity, TrendingUp } from "lucide-react";

interface MetricsSummaryProps {
  totalForecastVolume: number;
  totalTrucksNeeded: number;
}

export function MetricsSummary({
  totalForecastVolume,
  totalTrucksNeeded,
}: MetricsSummaryProps) {
  // Deviation from historical norm (mock value for now)
  const deviationPct = Math.round(((totalForecastVolume - 320) / 320) * 100);
  const isPositive = deviationPct > 0;

  return (
    <div className="grid gap-4 md:grid-cols-3">
      {/* Total Forecast */}
      <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-5 flex flex-col gap-3">
        <div className="flex items-center justify-between">
          <span className="text-xs font-semibold text-slate-500 uppercase tracking-wider">
            Прогноз отгрузок (2ч)
          </span>
          <Activity className="h-4 w-4 text-indigo-400" />
        </div>
        <div className="text-3xl font-bold text-slate-50 tabular-nums">
          {totalForecastVolume}
          <span className="text-sm font-normal text-slate-500 ml-2">
            емкостей
          </span>
        </div>
      </div>

      {/* Trucks Required */}
      <div className="rounded-xl border border-indigo-500/20 bg-indigo-950/30 p-5 flex flex-col gap-3 relative overflow-hidden">
        <div className="absolute -top-2 -right-2 opacity-[0.06]">
          <Truck className="h-24 w-24 text-indigo-300" />
        </div>
        <div className="flex items-center justify-between relative">
          <span className="text-xs font-semibold text-indigo-300/80 uppercase tracking-wider">
            Требуется фур
          </span>
          <Truck className="h-4 w-4 text-indigo-400" />
        </div>
        <div className="text-3xl font-bold text-indigo-50 tabular-nums relative">
          {totalTrucksNeeded}
        </div>
        <span className="text-[11px] text-indigo-300/50">
          Расчёт: 33 паллеты / фура
        </span>
      </div>

      {/* System Status (deviation from norm) */}
      <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-5 flex flex-col gap-3">
        <div className="flex items-center justify-between">
          <span className="text-xs font-semibold text-slate-500 uppercase tracking-wider">
            Отклонение от нормы
          </span>
          <TrendingUp className="h-4 w-4 text-slate-400" />
        </div>
        <div className="flex items-baseline gap-2">
          <span
            className={`text-3xl font-bold tabular-nums ${
              isPositive ? "text-amber-400" : "text-emerald-400"
            }`}
          >
            {isPositive ? "+" : ""}
            {deviationPct}%
          </span>
        </div>
        <span className="text-[11px] text-slate-500">
          {isPositive
            ? "ML прогноз выше исторической нормы — готовим резерв"
            : "ML прогноз ниже нормы — можно сократить вызовы"}
        </span>
      </div>
    </div>
  );
}
