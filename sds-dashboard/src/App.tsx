import { useState, useCallback, useEffect } from "react";
import { Header } from "./components/Header";
import { MetricsSummary } from "./components/MetricsSummary";
import { AlertsList } from "./components/AlertsList";
import { AnalyticsChart } from "./components/AnalyticsChart";
import { ToastContainer, showToast } from "./components/Toast";
import {
  fetchDashboardData,
  advanceTime as apiAdvanceTime,
} from "./data/mockData";
import type { DashboardData, TimelinePoint } from "./data/mockData";

const EMPTY_DASHBOARD: DashboardData = {
  system_time: new Date().toISOString(),
  summary: { total_forecast_volume: 0, total_trucks_needed: 0 },
  routes: [],
  chart_data: { route_id: "", timeline: [] },
  alerts: [],
};

function App() {
  const [selectedRoute, setSelectedRoute] = useState<string>("");
  const [isAdvancing, setIsAdvancing] = useState(false);
  const [dashboard, setDashboard] = useState<DashboardData>(EMPTY_DASHBOARD);

  // ─── Fetch data from backend ───────────────────────────
  const refreshData = useCallback(async (route?: string) => {
    try {
      const data = await fetchDashboardData(route);
      setDashboard(data);
      if (!selectedRoute && data.chart_data?.route_id) {
        setSelectedRoute(String(data.chart_data.route_id));
      }
    } catch (err) {
      console.error("API error:", err);
      showToast("Ошибка связи с бэкендом", "error");
    }
  }, [selectedRoute]);

  // ─── Initial load ──────────────────────────────────────
  useEffect(() => {
    (async () => {
      try {
        const data = await fetchDashboardData();
        setDashboard(data);
        // Pick source route from response
        const routes = data.routes ?? [];
        const initial =
          data.chart_data?.route_id
            ? String(data.chart_data.route_id)
            : routes.length > 0
              ? String(routes[0])
              : "";
        setSelectedRoute(initial);
      } catch (err) {
        console.error("Initial load failed:", err);
        showToast("Не удалось подключиться к серверу. Убедись что python3 server.py запущен.", "error");
      }
    })();
  }, []);

  // ─── Advance time (+30 min) via POST /api/advance_time ─
  const advanceTime = useCallback(async () => {
    setIsAdvancing(true);
    try {
      const result = await apiAdvanceTime();
      showToast(`Время сдвинуто → ${result.new_time}. ML-модель пересчитала прогноз.`, "info");
      await refreshData(selectedRoute);
    } catch (err) {
      console.error("Advance time error:", err);
      showToast("Ошибка при сдвиге времени", "error");
    } finally {
      setIsAdvancing(false);
    }
  }, [selectedRoute, refreshData]);

  // ─── When route changes, re-fetch ─────────────────────
  useEffect(() => {
    if (selectedRoute) {
      refreshData(selectedRoute);
    } else {
      refreshData();
    }
  }, [selectedRoute, refreshData]);

  // ─── Polling every 5s ─────────────────────────────────
  useEffect(() => {
    if (!selectedRoute) return;
    const interval = setInterval(() => refreshData(selectedRoute), 5000);
    return () => clearInterval(interval);
  }, [selectedRoute, refreshData]);

  // ─── Confidence intervals for chart ───────────────────
  const chartTimeline: (TimelinePoint & { confidence?: [number, number] | null })[] =
    dashboard.chart_data.timeline.map((pt) => ({
      ...pt,
      confidence:
        pt.confidence_lower != null && pt.confidence_upper != null
          ? [pt.confidence_lower, pt.confidence_upper]
          : null,
    }));

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100 flex flex-col antialiased">
      <Header
        systemTime={dashboard.system_time}
        onAdvanceTime={advanceTime}
        isAdvancing={isAdvancing}
      />

      <main className="flex-1 p-6 max-w-[1600px] w-full mx-auto">
        <div className="mb-6">
          <MetricsSummary
            totalForecastVolume={dashboard.summary.total_forecast_volume}
            totalTrucksNeeded={dashboard.summary.total_trucks_needed}
          />
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6" style={{ minHeight: "calc(100vh - 280px)" }}>
          <div className="lg:col-span-8">
            <AnalyticsChart
              routeId={dashboard.chart_data.route_id}
              routes={(dashboard.routes ?? []).map(String)}
              timeline={chartTimeline}
              forecastSteps={dashboard.meta?.forecast_steps}
              onSelectRoute={setSelectedRoute}
            />
          </div>

          <div className="lg:col-span-4">
            <AlertsList
              alerts={dashboard.alerts}
              selectedRouteId={selectedRoute}
              onSelectRoute={setSelectedRoute}
            />
          </div>
        </div>
      </main>

      <ToastContainer />
    </div>
  );
}

export default App;
