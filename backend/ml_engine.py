"""
ML Engine — обёртка над solution_wape_fourier для веб-приложения.

Весь ML-код (2157 строк) загружается из оригинального solution скрипта
через importlib. MLEngine — тонкий слой, который:
1) Загружает данные через ml.load_data / ml.label_encode_ids
2) Загружает обученные LightGBM модели и артефакты (hist_maps, route_office)
3) Строит фичи через ml.add_features / ml.build_feature_cols
4) Делает инференс через ml.build_step_test_matrix / ml.apply_step_lag_alignment
5) Строит исторический бейзлайн через ml.build_hist_baseline
6) Вычисляет метрики через ml.compute_metrics
"""
from __future__ import annotations

import importlib.util
import json
import logging
import math
import pickle
import sys
from datetime import timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────
# Загрузка ПОЛНОГО ML-модуля из solution_wape_fourier (1).py
# Все 2157 строк оригинального solution доступны через «ml.*»
# ─────────────────────────────────────────────────────────────
_SCRIPT_PATH = Path(__file__).resolve().parent.parent / "solution_wape_fourier (1).py"
if not _SCRIPT_PATH.exists():
    raise FileNotFoundError(f"ML-скрипт не найден: {_SCRIPT_PATH}")

_spec = importlib.util.spec_from_file_location("solution_wape_fourier", str(_SCRIPT_PATH))
ml = importlib.util.module_from_spec(_spec)
sys.modules["solution_wape_fourier"] = ml
_spec.loader.exec_module(ml)

logger.info("ML-модуль загружен из %s (%d байт)", _SCRIPT_PATH.name, _SCRIPT_PATH.stat().st_size)

# ─────────────────────────────────────────────────────────────
# Реэкспорт ВСЕХ публичных объектов из solution
# (чтобы train_models.py мог делать «from ml_engine import ...»)
# ─────────────────────────────────────────────────────────────
Config = ml.Config
label_encode_ids = ml.label_encode_ids
add_features = ml.add_features
add_time_features = ml.add_time_features
build_feature_cols = ml.build_feature_cols
build_test_hist_maps = ml.build_test_hist_maps
build_hist_baseline = ml.build_hist_baseline
build_step_test_matrix = ml.build_step_test_matrix
apply_step_time_alignment = ml.apply_step_time_alignment
apply_step_lag_alignment = ml.apply_step_lag_alignment
prepare_supervised = ml.prepare_supervised
get_base_lgb_params = ml.get_base_lgb_params
get_step_params = ml.get_step_params
get_device_params = ml.get_device_params
compute_metrics = ml.compute_metrics
safe_ratio = ml.safe_ratio
clip_predictions = ml.clip_predictions
add_group_history_mean = ml.add_group_history_mean
make_dataset = ml.make_dataset
train_one_fold = ml.train_one_fold
train_seed_models = ml.train_seed_models
compute_step_bias = ml.compute_step_bias
aggregate_importance = ml.aggregate_importance
select_pruned_features = ml.select_pruned_features
flatten_val_preds = ml.flatten_val_preds
finalize_val_preds = ml.finalize_val_preds
compute_seed_weights = ml.compute_seed_weights
combine_seed_val_preds = ml.combine_seed_val_preds
summarize_validation = ml.summarize_validation
apply_bias_to_val_preds = ml.apply_bias_to_val_preds
compute_global_k = ml.compute_global_k
compute_step_k_map = ml.compute_step_k_map
apply_step_k_to_preds = ml.apply_step_k_to_preds
apply_recursive_smoothing_to_val_preds = ml.apply_recursive_smoothing_to_val_preds
build_val_baseline_preds = ml.build_val_baseline_preds
optimize_blend_and_k = ml.optimize_blend_and_k
optimize_stepwise_blend_and_k = ml.optimize_stepwise_blend_and_k
apply_stepwise_blend = ml.apply_stepwise_blend
predict_test = ml.predict_test
build_time_holdout_masks = ml.build_time_holdout_masks
split_val_preds_by_masks = ml.split_val_preds_by_masks
map_series_with_fallback = ml.map_series_with_fallback
make_smoothed_wape_objective = ml.make_smoothed_wape_objective
competition_feval = ml.competition_feval
time_splits = ml.time_splits
ensure_dirs = ml.ensure_dirs
timestamp_run_id = ml.timestamp_run_id
save_experiment_result = ml.save_experiment_result
aggregate_records = ml.aggregate_records
try_train_backend = ml.try_train_backend
build_feature_cache_path = ml.build_feature_cache_path
make_submission_ensemble = ml.make_submission_ensemble
TrainResult = ml.TrainResult
env_bool = ml.env_bool
env_int = ml.env_int
env_float = ml.env_float
env_int_list = ml.env_int_list

# По умолчанию берём полный горизонт (10 шагов по 30 минут) и
# разрешаем переопределить его через переменную окружения.
DASHBOARD_FORECAST_STEPS = max(1, env_int("DASHBOARD_FORECAST_STEPS", 10))
TRUCK_CAPACITY = max(1, env_int("TRUCK_CAPACITY", 33))


class MLEngine:
    """
    Движок ML для веб-дашборда.

    Загружает обученные LightGBM-модели и все артефакты, созданные
    train_models.py (который использует ТОЧНО тот же solution_wape_fourier).
    Инференс, feature engineering, baseline — всё из оригинального скрипта.
    """

    def __init__(self, data_dir: str = None, models_dir: str = None):
        base = Path(__file__).resolve().parent
        self.data_dir = Path(data_dir) if data_dir else base / "data"
        self.models_dir = Path(models_dir) if models_dir else base / "models"

        # ML state
        self.cfg: Optional[Config] = None
        self.train_df: Optional[pd.DataFrame] = None
        self.test_df: Optional[pd.DataFrame] = None
        self.models: Dict[int, lgb.Booster] = {}
        self.model_steps: List[int] = []
        self.hist_maps: Dict[str, object] = {}
        self.route_office: Optional[pd.Series] = None
        self.feature_cols: List[str] = []
        self.last_rows: Optional[pd.DataFrame] = None
        self.forecast_steps: int = DASHBOARD_FORECAST_STEPS

        # Dashboard state
        self.current_virtual_time: Optional[pd.Timestamp] = None
        self._all_routes: List = []
        self._all_routes_set: set = set()
        self._snapshot_time: Optional[pd.Timestamp] = None
        self._snapshot_data: Optional[Dict[str, object]] = None

    # ==========================================================
    #  ИНИЦИАЛИЗАЦИЯ
    # ==========================================================
    def load_data_and_models(self):
        """Загрузка данных, label encoding, моделей и артефактов."""
        logger.info("=" * 60)
        logger.info("ML Engine: инициализация")
        logger.info("  data_dir:   %s", self.data_dir)
        logger.info("  models_dir: %s", self.models_dir)

        # -- 1. Конфигурация (из solution) --
        self.cfg = ml.Config()
        self.cfg.forecast_points = self.forecast_steps
        self.cfg.use_status_features = False
        self.cfg.use_gpu = False
        self.cfg.use_multi_seed = False
        self.cfg.seeds = [42]
        logger.info("  Config: forecast_points=%d, use_hist_agg=%s, "
                     "use_office_roll_agg=%s, use_step_lag_alignment=%s",
                     self.cfg.forecast_points, self.cfg.use_hist_agg,
                     self.cfg.use_office_roll_agg, self.cfg.use_step_lag_alignment)

        # -- 2. Загрузка parquet --
        train_path = self.data_dir / "train_team_track.parquet"
        test_path = self.data_dir / "test_team_track.parquet"

        if train_path.exists():
            self.train_df = pd.read_parquet(train_path)
            self.train_df["timestamp"] = pd.to_datetime(self.train_df["timestamp"])
            logger.info("  train загружен: %s", self.train_df.shape)
        else:
            logger.error("  train не найден: %s", train_path)
            self.train_df = pd.DataFrame()

        if test_path.exists():
            self.test_df = pd.read_parquet(test_path)
            self.test_df["timestamp"] = pd.to_datetime(self.test_df["timestamp"])
            logger.info("  test загружен: %s", self.test_df.shape)
            self.current_virtual_time = self.test_df["timestamp"].min()
        else:
            logger.warning("  test не найден: %s", test_path)
            self.test_df = pd.DataFrame()
            if not self.train_df.empty:
                self.current_virtual_time = self.train_df["timestamp"].max()
            else:
                self.current_virtual_time = pd.Timestamp("2026-04-10T12:00:00")

        # -- 3. Label encoding (ТОЧНО как в solution main()) --
        if not self.train_df.empty:
            test_for_enc = self.test_df if not self.test_df.empty else pd.DataFrame()
            ml.label_encode_ids(self.train_df, test_for_enc, ["route_id", "office_from_id"])
            if not self.test_df.empty:
                self.test_df = test_for_enc
            logger.info("  label_encode_ids применён")

        # -- 4. Сортировка (для корректных лагов, как в solution main()) --
        if not self.train_df.empty:
            self.train_df = self.train_df.sort_values(["route_id", "timestamp"]).reset_index(drop=True)
        if not self.test_df.empty:
            self.test_df = self.test_df.sort_values(["route_id", "timestamp"]).reset_index(drop=True)

        # -- 5. Гарантируем target_2h в test --
        if not self.test_df.empty and "target_2h" not in self.test_df.columns:
            self.test_df["target_2h"] = np.nan

        # -- 6. Маршруты --
        if not self.test_df.empty:
            self._all_routes = sorted(self.test_df["route_id"].unique().tolist())
        elif not self.train_df.empty:
            self._all_routes = sorted(self.train_df["route_id"].unique().tolist())
        self._all_routes_set = set(self._all_routes)
        logger.info("  Маршрутов: %d", len(self._all_routes))

        # -- 7. Загрузка LightGBM моделей --
        self._load_models()

        # -- 8. Загрузка feature_cols --
        fc_path = self.models_dir / "feature_cols.json"
        if fc_path.exists():
            with open(fc_path) as f:
                self.feature_cols = json.load(f)
            logger.info("  feature_cols: %d признаков", len(self.feature_cols))
        elif self.models:
            first_model = next(iter(self.models.values()))
            self.feature_cols = first_model.feature_name()
            logger.info("  feature_cols из модели: %d", len(self.feature_cols))

        # -- 9. Загрузка hist_maps (solution build_test_hist_maps) --
        hm_path = self.models_dir / "hist_maps.pkl"
        if hm_path.exists():
            with open(hm_path, "rb") as f:
                self.hist_maps = pickle.load(f)
            logger.info("  hist_maps загружены (%d ключей)", len(self.hist_maps))
        elif not self.train_df.empty:
            logger.info("  hist_maps.pkl не найден -> пересчитываю...")
            self._ensure_time_cols(self.train_df)
            self.hist_maps = ml.build_test_hist_maps(self.train_df, self.cfg.target_col)
            logger.info("  hist_maps построены (%d ключей)", len(self.hist_maps))

        # -- 10. Загрузка route_office --
        ro_path = self.models_dir / "route_office.pkl"
        if ro_path.exists():
            with open(ro_path, "rb") as f:
                self.route_office = pickle.load(f)
            logger.info("  route_office: %d записей", len(self.route_office))
        elif not self.train_df.empty and "office_from_id" in self.train_df.columns:
            self.route_office = (
                self.train_df.drop_duplicates("route_id")
                .set_index("route_id")["office_from_id"]
            )
            logger.info("  route_office из train_df: %d", len(self.route_office))
        else:
            self.route_office = pd.Series(dtype=np.int32)

        # -- 11. Подготовка time-колонок --
        if not self.train_df.empty:
            self._ensure_time_cols(self.train_df)

        # -- 12. last_rows для build_step_test_matrix --
        if not self.train_df.empty:
            self._build_last_rows_from_train()

        self._invalidate_snapshot_cache()

        logger.info("=" * 60)
        logger.info("ML Engine ГОТОВ: %d моделей, %d признаков, время=%s",
                     len(self.models), len(self.feature_cols), self.current_virtual_time)

    def _ensure_time_cols(self, df: pd.DataFrame):
        """Добавляет half_hour и dayofweek если их нет."""
        if "half_hour" not in df.columns:
            df["half_hour"] = (df["timestamp"].dt.hour * 2
                               + df["timestamp"].dt.minute // 30).astype(np.int8)
        if "dayofweek" not in df.columns:
            df["dayofweek"] = df["timestamp"].dt.dayofweek.astype(np.int8)

    def _build_last_rows_from_train(self):
        """
        Строит last_rows — DataFrame indexed by route_id с фичами последней строки.
        Использует ml.add_features (из solution) для генерации полного набора фичей.
        Нужен для ml.build_step_test_matrix при инференсе.
        """
        if self.train_df is None or self.train_df.empty:
            self.last_rows = pd.DataFrame()
            return

        # 1100 строк на маршрут = ~23 дня (хватит для tlag_1008)
        tail_n = 1100
        tail_df = self.train_df.groupby("route_id", sort=False).tail(tail_n)
        tail_df = tail_df.sort_values(["route_id", "timestamp"]).reset_index(drop=True)

        try:
            featured = ml.add_features(tail_df, self.cfg, [])
            self.last_rows = featured.groupby("route_id").tail(1).set_index("route_id")
            logger.info("  last_rows: %s", self.last_rows.shape)
        except Exception as e:
            logger.error("  Ошибка генерации last_rows: %s", e)
            self.last_rows = self.train_df.groupby("route_id").tail(1).set_index("route_id")

    def _invalidate_snapshot_cache(self):
        self._snapshot_time = None
        self._snapshot_data = None

    def _load_models(self):
        """Загружает все model_step_*.txt и синхронизирует число шагов прогноза."""
        self.models = {}
        self.model_steps = []

        step_files = sorted(self.models_dir.glob("model_step_*.txt"))
        if not step_files:
            logger.warning("  В %s не найдено ни одной модели model_step_*.txt", self.models_dir)
            return

        for model_file in step_files:
            name = model_file.stem
            try:
                step = int(name.split("_")[-1])
            except Exception:
                logger.warning("  Пропуск файла с неподходящим именем: %s", model_file.name)
                continue

            try:
                self.models[step] = lgb.Booster(model_file=str(model_file))
                logger.info("  Модель шага %d загружена", step)
            except Exception as exc:
                logger.error("  Ошибка загрузки %s: %s", model_file.name, exc)

        self.model_steps = sorted(self.models)
        if self.model_steps:
            self.forecast_steps = int(max(self.model_steps))
            self.cfg.forecast_points = self.forecast_steps
            if self.forecast_steps != DASHBOARD_FORECAST_STEPS:
                logger.warning(
                    "  Горизонт прогноза скорректирован до %d шагов по наличию моделей (requested=%d)",
                    self.forecast_steps,
                    DASHBOARD_FORECAST_STEPS,
                )
            logger.info("  Используем шаги моделей: %s", self.model_steps)

    def _get_or_build_snapshot(self) -> Dict[str, object]:
        """Кэширует сводку по всем маршрутам для текущего виртуального времени."""
        if (
            self._snapshot_data is not None
            and self._snapshot_time is not None
            and self.current_virtual_time == self._snapshot_time
        ):
            return self._snapshot_data

        self._snapshot_data = self._build_global_snapshot()
        self._snapshot_time = self.current_virtual_time
        return self._snapshot_data

    def _build_global_snapshot(self) -> Dict[str, object]:
        """Строит прогнозы/сводку/алерты по всем маршрутам на текущий момент времени."""
        route_forecasts: Dict[object, List[dict]] = {}
        alerts: List[dict] = []
        total_forecast = 0.0
        total_trucks = 0

        for route_id in self._all_routes:
            points = self._build_forecast(route_id)
            route_forecasts[route_id] = points

            fc_vals = [float(pt["forecast"]) for pt in points if pt.get("forecast") is not None]
            if not fc_vals:
                continue

            route_sum = float(sum(fc_vals))
            if route_sum <= 0:
                continue

            total_forecast += route_sum
            trucks = int(math.ceil(route_sum / TRUCK_CAPACITY))
            total_trucks += trucks

            peak_point = max(points, key=lambda p: float(p.get("forecast") or 0.0))
            peak_step = int(peak_point.get("step", 0))

            alerts.append({
                "route_id": str(route_id),
                "office_id": str(self._get_office_id(route_id)),
                "predicted_peak": round(float(peak_point.get("forecast") or 0.0), 1),
                "recommended_trucks": trucks,
                "peak_time": str(peak_point.get("time", "")),
                "time_to_peak_minutes": peak_step * 30,
            })

        alerts.sort(key=lambda a: (a["recommended_trucks"], a["predicted_peak"]), reverse=True)

        return {
            "route_forecasts": route_forecasts,
            "summary": {
                "total_forecast_volume": round(total_forecast, 1),
                "total_trucks_needed": int(total_trucks),
            },
            "alerts": alerts,
        }

    # ==========================================================
    #  ПУБЛИЧНЫЕ МЕТОДЫ
    # ==========================================================
    def get_available_routes(self) -> List:
        return self._all_routes

    def advance_time(self, minutes: int = 30) -> pd.Timestamp:
        """Сдвиг виртуального времени на N минут."""
        if self.current_virtual_time is not None:
            self.current_virtual_time += timedelta(minutes=minutes)
            if not self.test_df.empty:
                max_time = self.test_df["timestamp"].max()
                if self.current_virtual_time > max_time:
                    logger.warning("Конец тестовой выборки, время сброшено")
                    self.current_virtual_time = self.test_df["timestamp"].min()
            self._invalidate_snapshot_cache()
        return self.current_virtual_time

    def get_dashboard_data(self, route_id) -> dict:
        """
        Основной метод: собирает данные для фронтенда.
        history + ML forecast + baseline + alerts.
        """
        if self.current_virtual_time is None:
            self.load_data_and_models()

        route_id = self._cast_route_id(route_id)
        time_str = self.current_virtual_time.strftime("%Y-%m-%dT%H:%M:%SZ")
        snapshot = self._get_or_build_snapshot()
        route_forecasts = snapshot.get("route_forecasts", {})

        # 1. История
        timeline = self._build_history(route_id)

        # 2. ML прогноз
        forecast_points = route_forecasts.get(route_id, [])
        if not forecast_points:
            forecast_points = self._build_forecast(route_id)
        timeline.extend(forecast_points)

        return {
            "system_time": time_str,
            "routes": [str(r) for r in self._all_routes],
            "summary": snapshot.get("summary", {"total_forecast_volume": 0.0, "total_trucks_needed": 0}),
            "meta": {
                "forecast_steps": int(len(self.model_steps)),
                "routes_count": int(len(self._all_routes)),
                "data_mode": "full_test",
            },
            "chart_data": {
                "route_id": str(route_id),
                "timeline": timeline,
            },
            "alerts": snapshot.get("alerts", []),
        }

    # ==========================================================
    #  ПРИВАТНЫЕ МЕТОДЫ
    # ==========================================================
    def _cast_route_id(self, route_id):
        """Преобразование route_id к правильному типу."""
        if not self._all_routes:
            return route_id

        if route_id is None or route_id == "":
            return self._all_routes[0]

        casted = route_id
        if isinstance(self._all_routes[0], (int, np.integer)):
            try:
                casted = int(route_id)
            except (ValueError, TypeError):
                casted = route_id

        if casted not in self._all_routes_set:
            return self._all_routes[0]
        return casted

    def _get_office_id(self, route_id) -> object:
        """Получить office_id для route_id."""
        if self.route_office is not None and route_id in self.route_office.index:
            return self.route_office[route_id]
        return -1

    def _build_history(self, route_id) -> List[dict]:
        """
        Извлекает фактические данные за последние 24 часа.
        Baseline через ml.build_hist_baseline (из solution).
        """
        if self.train_df is None or self.train_df.empty:
            return []

        history_start = self.current_virtual_time - timedelta(hours=24)

        sub_train = self.train_df[
            (self.train_df["route_id"] == route_id)
            & (self.train_df["timestamp"] > history_start)
            & (self.train_df["timestamp"] <= self.current_virtual_time)
        ]

        sub_test = pd.DataFrame()
        if self.test_df is not None and not self.test_df.empty:
            sub_test = self.test_df[
                (self.test_df["route_id"] == route_id)
                & (self.test_df["timestamp"] > history_start)
                & (self.test_df["timestamp"] <= self.current_virtual_time)
            ]

        hist = (
            pd.concat([sub_train, sub_test])
            .drop_duplicates(subset=["timestamp"])
            .sort_values("timestamp")
        )
        if hist.empty:
            return []

        office_id = int(self._get_office_id(route_id))

        timeline = []
        for _, row in hist.iterrows():
            dt = row["timestamp"]
            baseline = self._get_baseline(route_id, dt, office_id)
            is_now = (dt == self.current_virtual_time)
            raw_fact = row.get("target_2h")
            fact_val = None if pd.isna(raw_fact) else float(raw_fact)

            timeline.append({
                "time": dt.strftime("%H:%M"),
                "fact": fact_val,
                "forecast": fact_val if is_now else None,
                "baseline": baseline,
            })

        return timeline

    def _build_forecast(self, route_id) -> List[dict]:
        """
        Инференс LightGBM для N шагов вперёд.
        Использует:
          - ml.build_step_test_matrix()    (solution строка ~1113)
          - ml.apply_step_lag_alignment()  (solution строка ~610)
          - ml.clip_predictions()          (solution строка ~1092)
          - ml.build_hist_baseline()       (solution строка ~1059)
        """
        if not self.models or not self.feature_cols:
            logger.warning("Нет моделей или feature_cols")
            return []

        if self.last_rows is None or self.last_rows.empty:
            logger.warning("last_rows пуст")
            return []

        step_test_base = pd.DataFrame([{
            "route_id": route_id,
            "timestamp": self.current_virtual_time,
        }])

        office_id = int(self._get_office_id(route_id))
        route_office_series = (
            self.route_office
            if self.route_office is not None
            else pd.Series(dtype=np.int32)
        )

        points = []
        for step in self.model_steps:

            future_time = self.current_virtual_time + timedelta(minutes=step * 30)
            step_test = step_test_base.copy()
            step_test["timestamp"] = future_time

            try:
                # ml.build_step_test_matrix — из solution (строит ВСЕ фичи для теста)
                X = ml.build_step_test_matrix(
                    step_test,
                    self.feature_cols,
                    self.last_rows,
                    route_office_series,
                    self.hist_maps,
                )

                # ml.apply_step_lag_alignment — из solution (коррекция лагов)
                if self.cfg.use_step_lag_alignment:
                    X = ml.apply_step_lag_alignment(X, step)

                # Инференс LightGBM
                raw_pred = self.models[step].predict(X)[0]
                pred = float(np.maximum(raw_pred, 0.0))

                # ml.clip_predictions — из solution
                if self.hist_maps:
                    clipped = ml.clip_predictions(
                        np.array([pred]),
                        np.array([route_id]),
                        self.hist_maps,
                        self.cfg,
                    )
                    pred = float(clipped[0])

            except Exception as e:
                logger.error("Инференс step=%d route=%s: %s", step, route_id, e)
                pred = 0.0

            baseline = self._get_baseline(route_id, future_time, office_id)

            points.append({
                "time": future_time.strftime("%H:%M"),
                "fact": None,
                "forecast": round(pred, 1),
                "baseline": baseline,
                "step": step,
            })

        return points

    def _get_baseline(self, route_id, dt, office_id: int) -> float:
        """
        Исторический бейзлайн через ml.build_hist_baseline (из solution).
        Средневзвешенное route+dow+halfhour (85%) + office (15%).
        """
        if not self.hist_maps:
            return 0.0
        try:
            ts = pd.Series([pd.Timestamp(dt)])
            route_ids = np.array([route_id])
            office_ids = np.array([office_id]) if office_id >= 0 else None
            base = ml.build_hist_baseline(route_ids, ts, office_ids, self.hist_maps)
            return round(float(base[0]), 1)
        except Exception:
            return 0.0
