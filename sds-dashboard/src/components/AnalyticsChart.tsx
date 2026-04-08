import type { TimelinePoint } from "../data/mockData";
import {
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  Area,
  ComposedChart,
  ReferenceLine,
} from "recharts";
import { Activity, ChevronDown } from "lucide-react";

interface AnalyticsChartProps {
  routeId: string;
  routes: string[];
  timeline: TimelinePoint[];
  forecastSteps?: number;
  onSelectRoute: (id: string) => void;
}

export function AnalyticsChart({
  routeId,
  routes,
  timeline,
  forecastSteps,
  onSelectRoute,
}: AnalyticsChartProps) {
  // Find the "now" boundary for the reference line
  const nowIndex = timeline.findIndex(
    (pt) => pt.fact !== null && pt.forecast !== null
  );
  const nowTime = nowIndex >= 0 ? timeline[nowIndex].time : null;
  const stepCount =
    forecastSteps ??
    timeline.filter((pt) => pt.fact === null && pt.forecast !== null).length;
  const horizonHours = (stepCount * 30) / 60;

  const CustomTooltip = ({ active, payload, label }: any) => {
    if (!active || !payload?.length) return null;

    return (
      <div className="bg-slate-900 border border-slate-700/60 p-3 rounded-lg shadow-2xl shadow-black/50 text-sm min-w-[160px]">
        <p className="text-slate-400 mb-2 pb-2 border-b border-slate-700/50 font-medium text-xs">
          {label}
        </p>
        {payload.map((entry: any, i: number) => {
          if (entry.dataKey === "confidence" || entry.value == null)
            return null;

          const labels: Record<string, [string, string]> = {
            fact: ["Факт", "#3b82f6"],
            forecast: ["ML Прогноз", "#8b5cf6"],
            baseline: ["Среднее ист.", "#64748b"],
          };
          const [name, color] = labels[entry.dataKey] || [
            entry.dataKey,
            entry.color,
          ];

          return (
            <div key={i} className="flex justify-between gap-6 py-0.5">
              <span className="flex items-center gap-1.5">
                <span
                  className="w-2 h-2 rounded-full inline-block"
                  style={{ backgroundColor: color }}
                />
                <span style={{ color }}>{name}</span>
              </span>
              <span className="font-bold text-slate-100 tabular-nums">
                {entry.value}
              </span>
            </div>
          );
        })}
      </div>
    );
  };

  return (
    <div className="h-full w-full flex flex-col bg-slate-900/60 rounded-xl border border-slate-800">
      {/* Chart Header */}
      <div className="p-5 pb-4 border-b border-slate-800 flex justify-between items-center">
        <div>
          <h2 className="text-lg font-semibold text-slate-100 flex items-center gap-2">
            <Activity className="w-5 h-5 text-indigo-400" />
            Прогноз отгрузок
          </h2>
          <p className="text-xs text-slate-500 mt-1">
            Окно прогнозирования: {stepCount} шагов ({horizonHours.toFixed(1)} ч) с шагом 30 мин
          </p>
        </div>

        <div className="flex items-center gap-4">
          {/* Legend */}
          <div className="hidden md:flex items-center gap-3 text-[11px] font-medium bg-slate-800/50 px-3 py-1.5 rounded-full border border-slate-700/50">
            <div className="flex items-center gap-1.5">
              <div className="w-3 h-0.5 rounded bg-blue-500" />
              Факт
            </div>
            <div className="flex items-center gap-1.5">
              <div className="w-3 h-0.5 rounded bg-violet-500 opacity-80" style={{ borderTop: "2px dashed #8b5cf6" }} />
              Прогноз
            </div>
            <div className="flex items-center gap-1.5">
              <div className="w-3 h-0.5 rounded bg-slate-500" />
              Среднее
            </div>
          </div>

          {/* Route Selector */}
          <div className="relative">
            <select
              value={routeId}
              onChange={(e) => onSelectRoute(e.target.value)}
              className="
                appearance-none bg-slate-800 border border-slate-700 text-slate-200 text-sm
                rounded-lg pl-3 pr-8 py-1.5 cursor-pointer
                focus:outline-none focus:ring-1 focus:ring-indigo-500/50 focus:border-indigo-500/50
              "
            >
              {routes.map((r) => (
                <option key={r} value={r}>
                  {r}
                </option>
              ))}
            </select>
            <ChevronDown className="w-3.5 h-3.5 text-slate-500 absolute right-2 top-1/2 -translate-y-1/2 pointer-events-none" />
          </div>
        </div>
      </div>

      {/* Chart Body */}
      <div className="flex-1 w-full p-4 min-h-[350px]">
        <ResponsiveContainer width="100%" height="100%">
          <ComposedChart
            data={timeline}
            margin={{ top: 10, right: 20, left: -10, bottom: 0 }}
          >
            <defs>
              <linearGradient
                id="confidenceGrad"
                x1="0"
                y1="0"
                x2="0"
                y2="1"
              >
                <stop offset="0%" stopColor="#8b5cf6" stopOpacity={0.2} />
                <stop offset="100%" stopColor="#8b5cf6" stopOpacity={0.02} />
              </linearGradient>
            </defs>

            <CartesianGrid
              strokeDasharray="3 3"
              stroke="#334155"
              strokeOpacity={0.4}
              vertical={false}
            />
            <XAxis
              dataKey="time"
              stroke="#64748b"
              tick={{ fill: "#94a3b8", fontSize: 12 }}
              tickLine={false}
              axisLine={false}
            />
            <YAxis
              stroke="#64748b"
              tick={{ fill: "#94a3b8", fontSize: 12 }}
              tickLine={false}
              axisLine={false}
              width={40}
            />
            <Tooltip content={<CustomTooltip />} />

            {/* "Now" reference line */}
            {nowTime && (
              <ReferenceLine
                x={nowTime}
                stroke="#6366f1"
                strokeDasharray="4 4"
                strokeOpacity={0.6}
                label={{
                  value: "Сейчас",
                  position: "top",
                  fill: "#818cf8",
                  fontSize: 11,
                  fontWeight: 600,
                }}
              />
            )}

            {/* Confidence Interval */}
            <Area
              type="monotone"
              dataKey="confidence"
              stroke="none"
              fill="url(#confidenceGrad)"
              activeDot={false}
              isAnimationActive={false}
            />

            {/* Baseline (thin gray) */}
            <Line
              type="monotone"
              dataKey="baseline"
              stroke="#475569"
              strokeWidth={1.5}
              strokeDasharray="4 4"
              dot={false}
              activeDot={false}
              isAnimationActive={false}
            />

            {/* Historical Fact (solid blue) */}
            <Line
              type="monotone"
              dataKey="fact"
              stroke="#3b82f6"
              strokeWidth={2.5}
              dot={{ r: 3, fill: "#3b82f6", strokeWidth: 0 }}
              activeDot={{ r: 5, stroke: "#3b82f6", strokeWidth: 2, fill: "#1e3a5f" }}
              connectNulls={false}
              isAnimationActive={false}
            />

            {/* ML Forecast (dashed purple) */}
            <Line
              type="monotone"
              dataKey="forecast"
              stroke="#8b5cf6"
              strokeWidth={2.5}
              strokeDasharray="8 4"
              dot={{ r: 3, fill: "#8b5cf6", strokeWidth: 0 }}
              activeDot={{ r: 5, stroke: "#8b5cf6", strokeWidth: 2, fill: "#2e1065" }}
              connectNulls={false}
              animationDuration={800}
            />
          </ComposedChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}
