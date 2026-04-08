/**
 * Типы данных и API-клиент для SDS Dashboard.
 * Все данные приходят с FastAPI бэкенда (http://localhost:8000).
 */

const API_BASE = "http://localhost:8000";

// ─── Типы ────────────────────────────────────────────────

export interface TimelinePoint {
  time: string;
  fact: number | null;
  forecast: number | null;
  baseline: number | null;
  confidence_lower?: number | null;
  confidence_upper?: number | null;
}

export interface AlertItem {
  route_id: string;
  office_id: string;
  predicted_peak: number;
  recommended_trucks: number;
  peak_time: string;
  time_to_peak_minutes: number;
}

export interface DashboardData {
  system_time: string;
  summary: {
    total_forecast_volume: number;
    total_trucks_needed: number;
  };
  meta?: {
    forecast_steps: number;
    routes_count: number;
    data_mode: string;
  };
  routes: string[];
  chart_data: {
    route_id: string;
    timeline: TimelinePoint[];
  };
  alerts: AlertItem[];
}

// ─── API-клиент ──────────────────────────────────────────

/** GET /api/routes — список маршрутов */
export async function fetchRoutes(): Promise<string[]> {
  const res = await fetch(`${API_BASE}/api/routes`);
  if (!res.ok) throw new Error(`fetchRoutes failed: ${res.status}`);
  return res.json();
}

/** GET /api/forecast?route_id=... — основные данные (history + ML forecast) */
export async function fetchDashboardData(routeId?: string): Promise<DashboardData> {
  const url = routeId
    ? `${API_BASE}/api/forecast?route_id=${encodeURIComponent(routeId)}`
    : `${API_BASE}/api/forecast`;
  const res = await fetch(url);
  if (!res.ok) throw new Error(`fetchDashboardData failed: ${res.status}`);
  return res.json();
}

/** POST /api/advance_time — сдвиг виртуального времени на +30 мин */
export async function advanceTime(): Promise<{ status: string; new_time: string }> {
  const res = await fetch(`${API_BASE}/api/advance_time`, { method: "POST" });
  if (!res.ok) throw new Error(`advanceTime failed: ${res.status}`);
  return res.json();
}

/** POST /api/dispatch — отправка заявки на транспорт */
export async function dispatchTrucks(routeId: string, trucks: number): Promise<{ status: string; message: string }> {
  const res = await fetch(`${API_BASE}/api/dispatch`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ route_id: routeId, trucks }),
  });
  if (!res.ok) throw new Error(`dispatchTrucks failed: ${res.status}`);
  return res.json();
}
