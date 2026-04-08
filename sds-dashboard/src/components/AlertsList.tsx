import { useState } from "react";
import type { AlertItem } from "../data/mockData";
import {
  AlertTriangle,
  Clock,
  MapPin,
  CheckCircle2,
  ChevronRight,
  Plus,
  Minus,
  Send,
} from "lucide-react";
import { showToast } from "./Toast";

interface AlertsListProps {
  alerts: AlertItem[];
  selectedRouteId: string;
  onSelectRoute: (id: string) => void;
}

export function AlertsList({
  alerts,
  selectedRouteId,
  onSelectRoute,
}: AlertsListProps) {
  const [adjustments, setAdjustments] = useState<Record<string, number>>({});
  const [dispatched, setDispatched] = useState<Record<string, boolean>>({});

  const getTrucks = (routeId: string, recommended: number) =>
    adjustments[routeId] ?? recommended;

  const adjustTrucks = (
    routeId: string,
    recommended: number,
    delta: number
  ) => {
    setAdjustments((prev) => ({
      ...prev,
      [routeId]: Math.max(0, (prev[routeId] ?? recommended) + delta),
    }));
  };

  const handleDispatch = async (routeId: string, trucks: number) => {
    try {
      const res = await fetch("http://localhost:8000/api/dispatch", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ route_id: routeId, trucks }),
      });
      const data = await res.json();
      setDispatched((prev) => ({ ...prev, [routeId]: true }));
      showToast(
        `✓ ${data.message} (маршрут ${routeId})`,
        "success"
      );
    } catch {
      showToast("Ошибка отправки заявки", "error");
    }
    // Reset dispatch status after a while (for demo purposes)
    setTimeout(() => {
      setDispatched((prev) => ({ ...prev, [routeId]: false }));
    }, 8000);
  };

  if (alerts.length === 0) {
    return (
      <div className="h-full flex flex-col bg-slate-900/60 border border-slate-800 rounded-xl">
        <div className="p-4 border-b border-slate-800">
          <h2 className="text-base font-semibold text-slate-100 flex items-center gap-2">
            <AlertTriangle className="w-4 h-4 text-amber-500" />
            Активные алерты
          </h2>
        </div>
        <div className="flex-1 flex items-center justify-center text-sm text-slate-600">
          Критических маршрутов нет
        </div>
      </div>
    );
  }

  return (
    <div className="h-full flex flex-col bg-slate-900/60 border border-slate-800 rounded-xl overflow-hidden">
      {/* Panel Header */}
      <div className="p-4 border-b border-slate-800 flex-none">
        <h2 className="text-base font-semibold text-slate-100 flex items-center gap-2">
          <AlertTriangle className="w-4 h-4 text-amber-500" />
          Активные алерты
          <span className="ml-auto text-xs font-normal bg-amber-500/10 text-amber-400 px-2 py-0.5 rounded-full">
            {alerts.length}
          </span>
        </h2>
        <p className="text-xs text-slate-500 mt-1">
          Маршруты с ожидаемым пиком нагрузки
        </p>
      </div>

      {/* Alerts List */}
      <div className="flex-1 overflow-y-auto p-3 space-y-3">
        {alerts.map((alert) => {
          const isSelected = selectedRouteId === alert.route_id;
          const isDispatched = dispatched[alert.route_id];
          const trucks = getTrucks(
            alert.route_id,
            alert.recommended_trucks
          );
          const isAdjusted = trucks !== alert.recommended_trucks;

          return (
            <div
              key={alert.route_id}
              onClick={() => onSelectRoute(alert.route_id)}
              className={`
                rounded-xl border p-4 cursor-pointer transition-all duration-200
                ${
                  isSelected
                    ? "bg-indigo-950/40 border-indigo-500/30 shadow-lg shadow-indigo-500/5"
                    : "bg-slate-800/30 border-slate-800 hover:bg-slate-800/60 hover:border-slate-700"
                }
              `}
            >
              {/* Route Info */}
              <div className="flex justify-between items-start mb-3">
                <div>
                  <h3 className="font-semibold text-sm text-slate-100 flex items-center gap-1.5">
                    <MapPin className="w-3.5 h-3.5 text-slate-500" />
                    {alert.route_id}
                    <span className="text-slate-600 font-normal ml-1">
                      → {alert.office_id}
                    </span>
                  </h3>
                  <div className="flex items-center gap-3 mt-1.5 text-xs text-slate-400">
                    <span className="flex items-center gap-1">
                      <AlertTriangle className="w-3.5 h-3.5 text-amber-500" />
                      Внимание! В {alert.peak_time} ожидается {alert.predicted_peak} емкостей. Рекомендуем {alert.recommended_trucks} машин
                    </span>
                  </div>
                </div>
                <ChevronRight
                  className={`w-4 h-4 text-slate-600 transition-all ${
                    isSelected ? "text-indigo-400 translate-x-0.5" : ""
                  }`}
                />
              </div>

              {/* Action Section */}
              <div className="mt-3 pt-3 border-t border-slate-700/40">
                {isDispatched ? (
                  <div className="flex items-center justify-center gap-2 text-emerald-400 bg-emerald-500/10 py-2.5 rounded-lg text-sm font-medium">
                    <CheckCircle2 className="w-4 h-4" />
                    Заявка отправлена ({trucks} шт.)
                  </div>
                ) : (
                  <div className="flex items-center gap-2">
                    {/* Truck Count Stepper */}
                    <div
                      className="flex items-center gap-1 bg-slate-900 border border-slate-700 rounded-lg px-1 py-0.5"
                      onClick={(e) => e.stopPropagation()}
                    >
                      <button
                        onClick={() =>
                          adjustTrucks(
                            alert.route_id,
                            alert.recommended_trucks,
                            -1
                          )
                        }
                        className="p-1 hover:bg-slate-700 rounded transition-colors text-slate-400 hover:text-slate-200"
                      >
                        <Minus className="w-3 h-3" />
                      </button>
                      <span
                        className={`text-sm font-bold w-6 text-center tabular-nums ${
                          isAdjusted ? "text-amber-400" : "text-slate-200"
                        }`}
                      >
                        {trucks}
                      </span>
                      <button
                        onClick={() =>
                          adjustTrucks(
                            alert.route_id,
                            alert.recommended_trucks,
                            1
                          )
                        }
                        className="p-1 hover:bg-slate-700 rounded transition-colors text-slate-400 hover:text-slate-200"
                      >
                        <Plus className="w-3 h-3" />
                      </button>
                    </div>

                    {/* Dispatch Button */}
                    <button
                      onClick={(e) => {
                        e.stopPropagation();
                        handleDispatch(alert.route_id, trucks);
                      }}
                      className={`
                        flex-1 flex items-center justify-center gap-2 py-2 rounded-lg text-sm font-semibold
                        transition-all duration-150
                        focus:outline-none focus:ring-2 focus:ring-offset-1 focus:ring-offset-slate-900
                        ${
                          isAdjusted
                            ? "bg-amber-600 hover:bg-amber-500 text-white focus:ring-amber-500"
                            : "bg-indigo-600 hover:bg-indigo-500 text-white focus:ring-indigo-500"
                        }
                      `}
                    >
                      <Send className="w-3.5 h-3.5" />
                      Подтвердить заявку
                    </button>
                  </div>
                )}
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}
