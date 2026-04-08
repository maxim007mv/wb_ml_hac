#!/usr/bin/env python3
"""
Решение соревнования WildHack — стабильная / улучшенная версия.

Основные цели:
- сохранить прямой многошаговый подход LightGBM
- автоматически выбирать работающий бэкенд (cuda -> gpu -> cpu)
- поддерживать пошаговую коррекцию смещений и опциональный мультисидовый ансамбль
- добавить исторические агрегаты по маршруту/времени без утечек данных
- опционально отсекать слабые признаки по результатам разминочного прохода важности
- сохранять артефакты и журналы экспериментов

Скрипт намеренно самодостаточный и консервативный: базовый режим работает
без каких-либо дополнительных функций.
"""
from __future__ import annotations

import json
import os
import time
import warnings
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")


# ============================================================================
# Конфигурация
# ============================================================================

def env_bool(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}


def env_int(name: str, default: int) -> int:
    value = os.environ.get(name)
    return int(value) if value is not None and value != "" else default


def env_float(name: str, default: float) -> float:
    value = os.environ.get(name)
    return float(value) if value is not None and value != "" else default


def env_int_list(name: str, default: List[int]) -> List[int]:
    value = os.environ.get(name)
    if not value:
        return default
    return [int(x.strip()) for x in value.split(",") if x.strip()]


@dataclass
class Config:
    data_dir: Path = Path(os.environ.get("DATA_DIR", "team"))
    target_col: str = os.environ.get("TARGET_COL", "target_2h")
    forecast_points: int = env_int("FORECAST_POINTS", 10)
    train_days: int = env_int("TRAIN_DAYS", 90)
    val_days: int = env_int("VAL_DAYS", 3)
    min_history_steps: int = env_int("MIN_HISTORY_STEPS", 336)

    profile: bool = env_bool("PROFILE", False)
    use_gpu: bool = env_bool("USE_GPU", True)
    prefer_cuda: bool = env_bool("PREFER_CUDA", False)
    parallel: bool = env_bool("PARALLEL", False)
    accuracy_first: bool = env_bool("ACCURACY_FIRST", False)

    # Честный тест-подобный режим: обучение без status_* и валидация на тех же
    # временных слотах, что и скрытое тестовое окно.
    use_status_features: bool = env_bool("USE_STATUS_FEATURES", False)
    use_blind_validation: bool = env_bool("USE_BLIND_VALIDATION", True)
    blind_val_weeks: int = env_int("BLIND_VAL_WEEKS", 3)
    use_strict_time_split: bool = env_bool("USE_STRICT_TIME_SPLIT", True)
    use_weekly_fourier: bool = env_bool("USE_WEEKLY_FOURIER", True)
    use_step_lag_alignment: bool = env_bool("USE_STEP_LAG_ALIGNMENT", True)
    use_office_roll_agg: bool = env_bool("USE_OFFICE_ROLL_AGG", True)
    use_hist_blend: bool = env_bool("USE_HIST_BLEND", True)
    use_stepwise_blend: bool = env_bool("USE_STEPWISE_BLEND", True)
    use_robust_calibration: bool = env_bool("USE_ROBUST_CALIBRATION", True)
    calibration_holdout_frac: float = env_float("CALIBRATION_HOLDOUT_FRAC", 0.35)
    calibration_min_rows: int = env_int("CALIBRATION_MIN_ROWS", 5000)
    robust_tolerance: float = env_float("ROBUST_TOLERANCE", 0.0003)
    force_global_k: bool = env_bool("FORCE_GLOBAL_K", True)
    use_step_k_calibration: bool = env_bool("USE_STEP_K_CALIBRATION", True)
    use_recursive_smoothing: bool = env_bool("USE_RECURSIVE_SMOOTHING", True)
    recursive_start_step: int = env_int("RECURSIVE_START_STEP", 6)
    recursive_direct_weight: float = env_float("RECURSIVE_DIRECT_WEIGHT", 0.85)
    submission_rounding: bool = env_bool("SUBMISSION_ROUNDING", True)
    auto_round_by_val: bool = env_bool("AUTO_ROUND_BY_VAL", True)

    use_step_bias: bool = env_bool("USE_STEP_BIAS", False)
    use_multi_seed: bool = env_bool("USE_MULTI_SEED", True)
    use_step_specific_params: bool = env_bool("USE_STEP_SPECIFIC_PARAMS", True)
    use_hist_agg: bool = env_bool("USE_HIST_AGG", True)
    use_office_agg: bool = env_bool("USE_OFFICE_AGG", True)
    use_pruned_features: bool = env_bool("USE_PRUNED_FEATURES", False)
    use_score_eval: bool = env_bool("USE_SCORE_EVAL", False)
    use_custom_wape_objective: bool = env_bool("USE_CUSTOM_WAPE_OBJECTIVE", False)
    use_weighted_seed_ensemble: bool = env_bool("USE_WEIGHTED_SEED_ENSEMBLE", True)
    use_clipping: bool = env_bool("USE_CLIPPING", True)
    use_stress_test: bool = env_bool("USE_STRESS_TEST", True)
    use_pseudo_labeling: bool = env_bool("USE_PSEUDO_LABELING", False)

    seeds: List[int] = field(default_factory=lambda: env_int_list("SEEDS", [42, 1337, 2025, 777, 999]))
    n_rounds: int = env_int("N_ROUNDS", 1500)
    early_stop: int = env_int("EARLY_STOP", 150)
    n_folds: int = env_int("N_FOLDS", 3)
    cpu_threads: int = env_int("CPU_THREADS", 0)
    gpu_platform_id: int = env_int("GPU_PLATFORM_ID", -1)
    gpu_device_id: int = env_int("GPU_DEVICE_ID", 0)

    prune_topk: int = env_int("PRUNE_TOPK", 80)
    prune_min_keep: int = env_int("PRUNE_MIN_KEEP", 35)
    bias_clip_low: float = env_float("BIAS_CLIP_LOW", 0.90)
    bias_clip_high: float = env_float("BIAS_CLIP_HIGH", 1.10)
    pred_clip_quantile: float = env_float("PRED_CLIP_QUANTILE", 0.995)
    wape_smooth_eps: float = env_float("WAPE_SMOOTH_EPS", 1.0)
    rbias_lambda: float = env_float("RBIAS_LAMBDA", 0.1)
    blend_grid_min: float = env_float("BLEND_GRID_MIN", 0.55)
    blend_grid_max: float = env_float("BLEND_GRID_MAX", 0.98)
    blend_grid_steps: int = env_int("BLEND_GRID_STEPS", 18)
    step_blend_grid_steps: int = env_int("STEP_BLEND_GRID_STEPS", 11)
    step_blend_cd_iters: int = env_int("STEP_BLEND_CD_ITERS", 2)
    k_clip_low: float = env_float("K_CLIP_LOW", 0.60)
    k_clip_high: float = env_float("K_CLIP_HIGH", 1.60)
    step_k_clip_low: float = env_float("STEP_K_CLIP_LOW", 0.90)
    step_k_clip_high: float = env_float("STEP_K_CLIP_HIGH", 1.12)

    outputs_dir: Path = Path(os.environ.get("OUTPUTS_DIR", "outputs"))

    def __post_init__(self):
        if not self.use_multi_seed:
            self.seeds = [self.seeds[0]]

        if self.profile:
            self.n_rounds = min(self.n_rounds, 150)
            self.early_stop = min(self.early_stop, 20)
            self.n_folds = min(self.n_folds, 2)
            self.forecast_points = min(self.forecast_points, 3)

        self.calibration_holdout_frac = float(np.clip(self.calibration_holdout_frac, 0.0, 0.8))
        self.calibration_min_rows = max(500, int(self.calibration_min_rows))

        if self.cpu_threads <= 0:
            if self.use_gpu:
                # Оставляем CPU-подготовку полностью параллельной, чтобы не голодал один GPU.
                self.cpu_threads = max(1, os.cpu_count() or 8)
            else:
                self.cpu_threads = max(1, (os.cpu_count() or 8) - 1)

        # При одном GPU пошаговый параллелизм joblib обычно вредит больше, чем помогает.
        if self.use_gpu and self.parallel:
            print("[Info] USE_GPU=1 and PARALLEL=1 detected -> forcing PARALLEL=0")
            self.parallel = False


# ============================================================================
# Вспомогательные функции
# ============================================================================

def ensure_dirs(cfg: Config) -> Dict[str, Path]:
    dirs = {
        "root": cfg.outputs_dir,
        "experiments": cfg.outputs_dir / "experiments",
        "submissions": cfg.outputs_dir / "submissions",
        "importances": cfg.outputs_dir / "importances",
        "oof": cfg.outputs_dir / "oof",
    }
    for p in dirs.values():
        p.mkdir(parents=True, exist_ok=True)
    return dirs


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    denom_true = float(np.maximum(y_true.sum(), 1e-9))
    wape = float(np.abs(y_pred - y_true).sum() / denom_true)
    rbias = float(np.abs(y_pred.sum() / denom_true - 1.0))
    return {"wape": wape, "rbias": rbias, "score": wape + rbias}


def timestamp_run_id() -> str:
    return time.strftime("%Y%m%d_%H%M%S")


def safe_ratio(numer: float, denom: float, low: float, high: float) -> float:
    if abs(denom) < 1e-12:
        return 1.0
    return float(np.clip(numer / denom, low, high))


def get_base_lgb_params(cfg: Config) -> Dict[str, object]:
    return {
        "objective": "regression_l1",
        "metric": "l1",
        "boosting_type": "gbdt",
        "num_leaves": 63,
        "learning_rate": 0.030,
        "feature_fraction": 0.80,
        "bagging_fraction": 0.80,
        "bagging_freq": 1,
        "min_child_samples": 50,
        "max_bin": 63,
        "lambda_l1": 0.5,
        "lambda_l2": 1.0,
        "verbose": -1,
        "num_threads": cfg.cpu_threads,
    }


def get_step_params(step: int, base_params: Dict[str, object], cfg: Config) -> Dict[str, object]:
    params = dict(base_params)
    if not cfg.use_step_specific_params:
        return params

    # Ближний горизонт выигрывает от более богатого дерева и чуть меньшей регуляризации.
    # Дальний горизонт требует более сильной регуляризации, но не настолько,
    # чтобы обучение тянулось тысячи раундов без достижения своей ёмкости.
    if step <= 2:
        params.update({
            "num_leaves": 95,
            "learning_rate": 0.035,
            "min_child_samples": 35,
            "feature_fraction": 0.88,
            "bagging_fraction": 0.88,
            "bagging_freq": 1,
            "lambda_l1": 0.2,
            "lambda_l2": 0.8,
        })
    elif step <= 5:
        params.update({
            "num_leaves": 63,
            "learning_rate": 0.030,
            "min_child_samples": 45,
            "feature_fraction": 0.82,
            "bagging_fraction": 0.82,
            "bagging_freq": 1,
            "lambda_l1": 0.5,
            "lambda_l2": 1.2,
        })
    else:
        params.update({
            "num_leaves": 47,
            "learning_rate": 0.026,
            "min_child_samples": 60,
            "feature_fraction": 0.75,
            "bagging_fraction": 0.78,
            "bagging_freq": 1,
            "lambda_l1": 0.8,
            "lambda_l2": 1.5,
        })
    return params


def try_train_backend(extra_params: Dict[str, object], base_params: Dict[str, object]) -> bool:
    try:
        rng = np.random.default_rng(42)
        X = rng.normal(size=(256, 12)).astype(np.float32)
        y = rng.normal(size=256).astype(np.float32)
        ds = lgb.Dataset(X, label=y)
        params = dict(base_params)
        params.update(extra_params)
        params["objective"] = "regression"
        params["metric"] = "l2"
        params["num_leaves"] = 15
        params["verbose"] = -1
        lgb.train(params, ds, num_boost_round=3, callbacks=[lgb.log_evaluation(period=0)])
        return True
    except Exception:
        return False


def get_device_params(cfg: Config, base_params: Dict[str, object]) -> Tuple[Dict[str, object], str, bool]:
    if not cfg.use_gpu:
        return {}, "cpu", False

    candidates: List[Tuple[str, Dict[str, object]]] = []
    if cfg.prefer_cuda:
        cuda_params: Dict[str, object] = {"device_type": "cuda", "gpu_use_dp": False, "max_bin": 63}
        if cfg.gpu_device_id >= 0:
            cuda_params["gpu_device_id"] = int(cfg.gpu_device_id)
        candidates.append(("cuda", cuda_params))

    gpu_params: Dict[str, object] = {"device": "gpu", "gpu_use_dp": False, "max_bin": 63}
    if cfg.gpu_platform_id >= 0:
        gpu_params["gpu_platform_id"] = int(cfg.gpu_platform_id)
    if cfg.gpu_device_id >= 0:
        gpu_params["gpu_device_id"] = int(cfg.gpu_device_id)
    candidates.append(("gpu", gpu_params))

    for name, extra in candidates:
        if try_train_backend(extra, base_params):
            return extra, name, True

    return {}, "cpu", False


def aggregate_records(records: List[Dict[str, object]]) -> pd.DataFrame:
    if not records:
        return pd.DataFrame()
    return pd.DataFrame(records)


def save_experiment_result(csv_path: Path, record: Dict[str, object]) -> None:
    row = pd.DataFrame([record])
    if csv_path.exists():
        prev = pd.read_csv(csv_path)
        out = pd.concat([prev, row], ignore_index=True)
    else:
        out = row
    out.to_csv(csv_path, index=False)


# ============================================================================
# Загрузка данных / признаки
# ============================================================================

def load_data(cfg: Config) -> Tuple[pd.DataFrame, pd.DataFrame]:
    candidates = [cfg.data_dir, Path("."), Path("team"), Path("data")]
    seen: set[str] = set()
    data_root: Optional[Path] = None
    for base in candidates:
        key = str(base.resolve()) if base.exists() else str(base)
        if key in seen:
            continue
        seen.add(key)
        train_candidate = base / "train_team_track.parquet"
        test_candidate = base / "test_team_track.parquet"
        if train_candidate.exists() and test_candidate.exists():
            data_root = base
            break

    if data_root is None:
        raise FileNotFoundError(
            f"Could not find train/test parquet files in DATA_DIR={cfg.data_dir} or fallback dirs (., team, data)"
        )

    if data_root != cfg.data_dir:
        print(f"  [Info] DATA_DIR fallback -> {data_root}")

    train_path = data_root / "train_team_track.parquet"
    test_path = data_root / "test_team_track.parquet"
    train_df = pd.read_parquet(train_path)
    test_df = pd.read_parquet(test_path)

    train_df = train_df.sort_values(["route_id", "timestamp"]).reset_index(drop=True)
    test_df = test_df.sort_values(["route_id", "timestamp"]).reset_index(drop=True)
    return train_df, test_df


def label_encode_ids(train_df: pd.DataFrame, test_df: pd.DataFrame, cols: List[str]) -> None:
    for col in cols:
        if col not in train_df.columns:
            continue
        all_vals = train_df[col].unique()
        if col in test_df.columns:
            all_vals = np.union1d(all_vals, test_df[col].unique())
        enc = {v: i for i, v in enumerate(sorted(all_vals))}
        train_df[col] = train_df[col].map(enc).astype(np.int32)
        if col in test_df.columns:
            test_df[col] = test_df[col].map(enc).fillna(-1).astype(np.int32)


def add_time_features(df: pd.DataFrame) -> None:
    ts = df["timestamp"]
    df["hour"] = ts.dt.hour.astype(np.int8)
    df["half_hour"] = (ts.dt.hour * 2 + ts.dt.minute // 30).astype(np.int8)
    df["dayofweek"] = ts.dt.dayofweek.astype(np.int8)
    df["day"] = ts.dt.day.astype(np.int8)
    df["is_weekend"] = (ts.dt.dayofweek >= 5).astype(np.int8)

    # Фурье-признаки помогают модели понять цикличность, например переход
    # 23:30 -> 00:00 и повторяющуюся недельную сезонность.
    hour_frac = (ts.dt.hour + ts.dt.minute / 60.0).astype(np.float32)
    hh_slot = (ts.dt.hour * 2 + ts.dt.minute // 30).astype(np.float32)
    dow = ts.dt.dayofweek.astype(np.float32)

    df["hour_sin"] = np.sin(2 * np.pi * hour_frac / 24.0).astype(np.float32)
    df["hour_cos"] = np.cos(2 * np.pi * hour_frac / 24.0).astype(np.float32)
    df["hour_sin2"] = np.sin(4 * np.pi * hour_frac / 24.0).astype(np.float32)
    df["hour_cos2"] = np.cos(4 * np.pi * hour_frac / 24.0).astype(np.float32)
    df["hour_sin3"] = np.sin(6 * np.pi * hour_frac / 24.0).astype(np.float32)
    df["hour_cos3"] = np.cos(6 * np.pi * hour_frac / 24.0).astype(np.float32)

    df["hh_sin"] = np.sin(2 * np.pi * hh_slot / 48.0).astype(np.float32)
    df["hh_cos"] = np.cos(2 * np.pi * hh_slot / 48.0).astype(np.float32)
    df["hh_sin2"] = np.sin(4 * np.pi * hh_slot / 48.0).astype(np.float32)
    df["hh_cos2"] = np.cos(4 * np.pi * hh_slot / 48.0).astype(np.float32)

    df["dow_sin"] = np.sin(2 * np.pi * dow / 7.0).astype(np.float32)
    df["dow_cos"] = np.cos(2 * np.pi * dow / 7.0).astype(np.float32)
    df["dow_sin2"] = np.sin(4 * np.pi * dow / 7.0).astype(np.float32)
    df["dow_cos2"] = np.cos(4 * np.pi * dow / 7.0).astype(np.float32)

    # Недельные гармоники (336 получасовых слотов) стабилизируют долгосрочные шаги.
    hweek = (ts.dt.dayofweek * 48 + ts.dt.hour * 2 + ts.dt.minute // 30).astype(np.float32)
    df["hweek_sin"] = np.sin(2 * np.pi * hweek / 336.0).astype(np.float32)
    df["hweek_cos"] = np.cos(2 * np.pi * hweek / 336.0).astype(np.float32)
    df["hweek_sin2"] = np.sin(4 * np.pi * hweek / 336.0).astype(np.float32)
    df["hweek_cos2"] = np.cos(4 * np.pi * hweek / 336.0).astype(np.float32)


def add_group_history_mean(df: pd.DataFrame, group_cols: List[str], target_col: str, out_col: str) -> None:
    grp = df.groupby(group_cols, sort=False)[target_col]
    cumsum_excl = grp.cumsum() - df[target_col]
    cnt_prev = grp.cumcount()
    values = np.where(cnt_prev > 0, cumsum_excl / np.maximum(cnt_prev, 1), np.nan)
    df[out_col] = pd.Series(values, index=df.index, dtype="float32")


def build_test_hist_maps(train_df: pd.DataFrame, target_col: str) -> Dict[str, object]:
    global_mean = float(train_df[target_col].mean())
    global_clip_high = float(train_df[target_col].quantile(0.995))
    route_mean = train_df.groupby("route_id")[target_col].mean().astype(np.float32)
    route_hh_mean = train_df.groupby(["route_id", "half_hour"])[target_col].mean().astype(np.float32)
    route_dow_hh_mean = train_df.groupby(["route_id", "dayofweek", "half_hour"])[target_col].mean().astype(np.float32)
    route_hh_median = train_df.groupby(["route_id", "half_hour"])[target_col].median().astype(np.float32)
    route_hh_std = train_df.groupby(["route_id", "half_hour"])[target_col].std().fillna(0).astype(np.float32)
    office_mean = train_df.groupby("office_from_id")[target_col].mean().astype(np.float32) if "office_from_id" in train_df.columns else pd.Series(dtype=np.float32)
    office_hh_mean = train_df.groupby(["office_from_id", "half_hour"])[target_col].mean().astype(np.float32) if "office_from_id" in train_df.columns else pd.Series(dtype=np.float32)
    office_dow_hh_mean = train_df.groupby(["office_from_id", "dayofweek", "half_hour"])[target_col].mean().astype(np.float32) if "office_from_id" in train_df.columns else pd.Series(dtype=np.float32)
    if "office_from_id" in train_df.columns:
        office_recent_24h = train_df.groupby("office_from_id")[target_col].apply(lambda s: float(s.tail(48).mean())).astype(np.float32)
        office_recent_7d = train_df.groupby("office_from_id")[target_col].apply(lambda s: float(s.tail(336).mean())).astype(np.float32)
    else:
        office_recent_24h = pd.Series(dtype=np.float32)
        office_recent_7d = pd.Series(dtype=np.float32)
    route_clip_high = train_df.groupby("route_id")[target_col].quantile(0.995).astype(np.float32)
    return {
        "global_mean": global_mean,
        "global_clip_high": global_clip_high,
        "route_mean": route_mean,
        "route_hh_mean": route_hh_mean,
        "route_dow_hh_mean": route_dow_hh_mean,
        "route_hh_median": route_hh_median,
        "route_hh_std": route_hh_std,
        "office_mean": office_mean,
        "office_hh_mean": office_hh_mean,
        "office_dow_hh_mean": office_dow_hh_mean,
        "office_recent_24h": office_recent_24h,
        "office_recent_7d": office_recent_7d,
        "route_clip_high": route_clip_high,
    }


def add_features(df: pd.DataFrame, cfg: Config, status_cols: List[str]) -> pd.DataFrame:
    df = df.copy()
    add_time_features(df)

    g = df.groupby("route_id", sort=False)
    tg = g[cfg.target_col]

    lag_list = sorted({
        1, 2, 3, 4, 6, 8, 12, 24, 36,
        47, 48, 49, 72,
        95, 96, 97,
        143, 144, 145,
        167, 168, 169,
        191, 192, 193,
        335, 336, 337,
        503, 504, 505,
        671, 672, 673,
        1007, 1008, 1009,
    })
    for lag in lag_list:
        df[f"tlag_{lag}"] = tg.shift(lag).astype(np.float32)

    shifted = tg.shift(1)
    for w in [4, 8, 12, 24, 48, 96, 168, 336, 672]:
        roll = shifted.groupby(df["route_id"]).rolling(w, min_periods=1)
        df[f"rmean_{w}"] = roll.mean().droplevel(0).astype(np.float32)
        if w >= 8 and w <= 336:
            df[f"rstd_{w}"] = roll.std().droplevel(0).astype(np.float32)
        if w in [24, 48, 96, 168, 336]:
            df[f"rmin_{w}"] = roll.min().droplevel(0).astype(np.float32)
            df[f"rmax_{w}"] = roll.max().droplevel(0).astype(np.float32)

    df["tdiff_1"] = tg.diff(1).astype(np.float32)
    df["tdiff_2"] = tg.diff(2).astype(np.float32)

    if cfg.use_status_features and status_cols:
        df["status_total"] = df[status_cols].sum(axis=1).astype(np.float32)
        df["status_mean"] = df[status_cols].mean(axis=1).astype(np.float32)
        df["status_max"] = df[status_cols].max(axis=1).astype(np.float32)
    else:
        df["status_total"] = 0.0
        df["status_mean"] = 0.0
        df["status_max"] = 0.0

    if cfg.use_status_features:
        for col_name in ["status_total", "status_mean"]:
            sg = df.groupby("route_id", sort=False)[col_name]
            for lag in [1, 2, 4, 8, 24, 48]:
                df[f"slag_{col_name}_{lag}"] = sg.shift(lag).astype(np.float32)

    if cfg.use_hist_agg:
        add_group_history_mean(df, ["route_id", "half_hour"], cfg.target_col, "route_hh_mean")
        add_group_history_mean(df, ["route_id", "dayofweek", "half_hour"], cfg.target_col, "route_dow_hh_mean")
        add_group_history_mean(df, ["route_id"], cfg.target_col, "route_mean")
        if cfg.use_office_agg and "office_from_id" in df.columns:
            add_group_history_mean(df, ["office_from_id"], cfg.target_col, "office_mean")
            add_group_history_mean(df, ["office_from_id", "half_hour"], cfg.target_col, "office_hh_mean")
            add_group_history_mean(df, ["office_from_id", "dayofweek", "half_hour"], cfg.target_col, "office_dow_hh_mean")

    if cfg.use_office_roll_agg and "office_from_id" in df.columns:
        office_target = df.groupby("office_from_id", sort=False)[cfg.target_col]
        office_shifted = office_target.shift(1)
        for w, name in [(48, "office_roll_24h"), (336, "office_roll_7d")]:
            roll = office_shifted.groupby(df["office_from_id"]).rolling(w, min_periods=1)
            df[name] = roll.mean().droplevel(0).astype(np.float32)

    tg2 = df.groupby("route_id", sort=False)[cfg.target_col]
    for step in range(1, cfg.forecast_points + 1):
        df[f"target_step_{step}"] = tg2.shift(-step)

    return df


def build_feature_cache_path(cfg: Config) -> Path:
    name = f"train_features_v9_fp{cfg.forecast_points}_hist{int(cfg.use_hist_agg)}_status{int(cfg.use_status_features)}.parquet"
    return cfg.data_dir / name


def build_feature_cols(train_df: pd.DataFrame, cfg: Config) -> List[str]:
    core = [
        "route_id", "office_from_id",
        "hour", "half_hour", "dayofweek", "day", "is_weekend",
        "hour_sin", "hour_cos", "hour_sin2", "hour_cos2", "hour_sin3", "hour_cos3",
        "hh_sin", "hh_cos", "hh_sin2", "hh_cos2",
        "dow_sin", "dow_cos", "dow_sin2", "dow_cos2",
        "hweek_sin", "hweek_cos", "hweek_sin2", "hweek_cos2",
    ]
    if cfg.use_status_features:
        core += ["status_total", "status_mean", "status_max"]

    feature_cols = (
        core
        + sorted(c for c in train_df.columns if c.startswith("tlag_"))
        + sorted(c for c in train_df.columns if c.startswith(("rmean_", "rstd_", "rmin_", "rmax_")))
        + sorted(c for c in train_df.columns if c.startswith("tdiff_"))
        + (sorted(c for c in train_df.columns if c.startswith("slag_")) if cfg.use_status_features else [])
    )
    if cfg.use_hist_agg:
        feature_cols += [c for c in ["route_mean", "route_hh_mean", "route_dow_hh_mean", "office_mean", "office_hh_mean", "office_dow_hh_mean"] if c in train_df.columns]
    if cfg.use_office_roll_agg:
        feature_cols += [c for c in ["office_roll_24h", "office_roll_7d"] if c in train_df.columns]
    feature_cols = [c for c in feature_cols if c in train_df.columns]
    # Дедупликация с сохранением порядка.
    return list(dict.fromkeys(feature_cols))


def apply_step_time_alignment(X: pd.DataFrame, ts: pd.Series, step: int) -> pd.DataFrame:
    if step <= 0:
        return X

    out = X.copy()
    ts_f = pd.to_datetime(ts) + pd.to_timedelta(30 * step, unit="m")

    if "hour" in out.columns:
        out["hour"] = ts_f.dt.hour.astype(np.int8).to_numpy()
    if "half_hour" in out.columns:
        out["half_hour"] = (ts_f.dt.hour * 2 + ts_f.dt.minute // 30).astype(np.int8).to_numpy()
    if "dayofweek" in out.columns:
        out["dayofweek"] = ts_f.dt.dayofweek.astype(np.int8).to_numpy()
    if "day" in out.columns:
        out["day"] = ts_f.dt.day.astype(np.int8).to_numpy()
    if "is_weekend" in out.columns:
        out["is_weekend"] = (ts_f.dt.dayofweek >= 5).astype(np.int8).to_numpy()

    hour_frac = (ts_f.dt.hour + ts_f.dt.minute / 60.0).astype(np.float32)
    hh_slot = (ts_f.dt.hour * 2 + ts_f.dt.minute // 30).astype(np.float32)
    dow = ts_f.dt.dayofweek.astype(np.float32)
    hweek = (ts_f.dt.dayofweek * 48 + ts_f.dt.hour * 2 + ts_f.dt.minute // 30).astype(np.float32)

    trig_map = {
        "hour_sin": np.sin(2 * np.pi * hour_frac / 24.0),
        "hour_cos": np.cos(2 * np.pi * hour_frac / 24.0),
        "hour_sin2": np.sin(4 * np.pi * hour_frac / 24.0),
        "hour_cos2": np.cos(4 * np.pi * hour_frac / 24.0),
        "hour_sin3": np.sin(6 * np.pi * hour_frac / 24.0),
        "hour_cos3": np.cos(6 * np.pi * hour_frac / 24.0),
        "hh_sin": np.sin(2 * np.pi * hh_slot / 48.0),
        "hh_cos": np.cos(2 * np.pi * hh_slot / 48.0),
        "hh_sin2": np.sin(4 * np.pi * hh_slot / 48.0),
        "hh_cos2": np.cos(4 * np.pi * hh_slot / 48.0),
        "dow_sin": np.sin(2 * np.pi * dow / 7.0),
        "dow_cos": np.cos(2 * np.pi * dow / 7.0),
        "dow_sin2": np.sin(4 * np.pi * dow / 7.0),
        "dow_cos2": np.cos(4 * np.pi * dow / 7.0),
        "hweek_sin": np.sin(2 * np.pi * hweek / 336.0),
        "hweek_cos": np.cos(2 * np.pi * hweek / 336.0),
        "hweek_sin2": np.sin(4 * np.pi * hweek / 336.0),
        "hweek_cos2": np.cos(4 * np.pi * hweek / 336.0),
    }
    for col, vals in trig_map.items():
        if col in out.columns:
            out[col] = vals.astype(np.float32)

    return out


def apply_step_lag_alignment(X: pd.DataFrame, step: int) -> pd.DataFrame:
    if step <= 1:
        return X

    lag_cols = [c for c in X.columns if c.startswith("tlag_")]
    if not lag_cols:
        return X

    lag_map: Dict[int, str] = {}
    for col in lag_cols:
        try:
            lag_map[int(col.split("_", 1)[1])] = col
        except Exception:
            continue
    if not lag_map:
        return X

    out = X.copy()
    max_lag = max(lag_map)
    for lag in sorted(lag_map):
        dst_col = lag_map[lag]
        src_lag = lag + step - 1
        if src_lag in lag_map:
            out[dst_col] = X[lag_map[src_lag]].to_numpy()
        elif src_lag > max_lag and max_lag in lag_map:
            out[dst_col] = X[lag_map[max_lag]].to_numpy()

    return out


# ============================================================================
# Разбивка на выборки / обучение
# ============================================================================

def prepare_supervised(train_df: pd.DataFrame, cfg: Config, test_df: Optional[pd.DataFrame] = None) -> Tuple[pd.DataFrame, pd.Series, pd.Series]:
    max_ts = train_df["timestamp"].max()
    val_cutoff = max_ts - pd.Timedelta(days=cfg.val_days)
    train_start = max_ts - pd.Timedelta(days=cfg.train_days + cfg.val_days)
    min_history = pd.Timedelta(minutes=30 * cfg.min_history_steps)

    route_min_ts = train_df.groupby("route_id")["timestamp"].transform("min")
    has_history = train_df["timestamp"] >= (route_min_ts + min_history)

    supervised = (
        has_history
        & train_df["target_step_1"].notna()
        & (train_df["timestamp"] >= train_start)
    )
    sup_df = train_df.loc[supervised].copy()

    is_val = sup_df["timestamp"] > val_cutoff
    is_train = ~is_val

    if cfg.use_blind_validation and test_df is not None and not test_df.empty:
        test_slots = np.sort((test_df["timestamp"].dt.hour * 2 + test_df["timestamp"].dt.minute // 30).astype(np.int16).unique())
        test_dow = set(test_df["timestamp"].dt.dayofweek.astype(np.int8).unique().tolist())

        candidate_mask = sup_df["dayofweek"].isin(test_dow) & sup_df["half_hour"].isin(test_slots)
        candidate_dates = sorted(pd.to_datetime(sup_df.loc[candidate_mask, "timestamp"]).dt.date.unique())
        if candidate_dates:
            keep_dates = max(cfg.val_days, cfg.blind_val_weeks)
            keep_dates = max(1, min(keep_dates, len(candidate_dates)))
            val_date_list = candidate_dates[-keep_dates:]
            val_dates = set(val_date_list)
            sup_dates = pd.to_datetime(sup_df["timestamp"]).dt.date

            is_val = candidate_mask & sup_dates.isin(val_dates)
            if cfg.use_strict_time_split:
                val_start_ts = pd.Timestamp(min(val_date_list))
                is_train = sup_df["timestamp"] < val_start_ts
            else:
                is_train = ~sup_dates.isin(val_dates)
            if int(is_val.sum()) == 0 or int(is_train.sum()) == 0:
                is_val = sup_df["timestamp"] > val_cutoff
                is_train = ~is_val

    return sup_df, is_train, is_val


def time_splits(df: pd.DataFrame, n_splits: int, val_days: int) -> List[Tuple[pd.Index, pd.Index]]:
    times = np.sort(df["timestamp"].unique())
    n = len(times)
    splits: List[Tuple[pd.Index, pd.Index]] = []
    for k in range(1, n_splits + 1):
        idx = int(n * k / (n_splits + 1))
        idx = min(max(idx, 1), n - 1)
        cutoff = times[idx]
        tr_idx = df.index[df["timestamp"] <= cutoff]
        vl_idx = df.index[(df["timestamp"] > cutoff) & (df["timestamp"] <= cutoff + pd.Timedelta(days=val_days))]
        if len(tr_idx) > 0 and len(vl_idx) > 0:
            splits.append((tr_idx, vl_idx))
    return splits


def make_dataset(X: pd.DataFrame, y: pd.Series, cat_features: List[str]) -> lgb.Dataset:
    return lgb.Dataset(X, label=y, categorical_feature=cat_features, free_raw_data=False)


def competition_feval(preds: np.ndarray, dataset: lgb.Dataset) -> Tuple[str, float, bool]:
    y_true = dataset.get_label()
    preds = np.maximum(preds, 0.0)
    m = compute_metrics(y_true, preds)
    return "comp_score", float(m["score"]), False


def make_smoothed_wape_objective(eps: float, rbias_lambda: float):
    """
    Гладкое приближение к WAPE + |Относительное смещение|.

    Точный WAPE на фиксированной обучающей выборке отличается от MAE только на
    константный знаменатель sum(y_true), но пользовательские цели LightGBM требуют
    градиентов и гессианов. Поэтому оптимизируем дифференцируемое приближение:

        sum(sqrt((pred - y)^2 + eps^2))
        + rbias_lambda * sqrt((sum(pred) - sum(y))^2 + eps^2)

    Точный знаменатель соревнования намеренно опущен. Он константен относительно
    предсказаний, поэтому не меняет оптимум, однако деление градиентов и гессианов
    на sum(y_true) делало их микроскопическими на полных фолдах обучения,
    фактически замораживая бустинг вблизи начального константного предсказания.

    Для устойчивости используем надёжный градиент первого порядка L1-типа с постоянным
    диагональным гессианом. Точные вторые производные потерь типа MAE становятся
    крохотными при больших остатках, из-за чего обновления Ньютона взрываются и
    часто приводят к остановке обучения после нескольких плохих деревьев.
    """
    eps = float(max(eps, 1e-6))
    rbias_lambda = float(max(rbias_lambda, 0.0))

    def _obj(preds: np.ndarray, dataset: lgb.Dataset):
        y_true = dataset.get_label().astype(np.float64)
        err = preds.astype(np.float64) - y_true
        scale = np.sqrt(err * err + eps * eps)
        grad = err / scale
        hess = np.ones_like(grad, dtype=np.float64)

        if rbias_lambda > 0.0:
            n = float(max(len(preds), 1))
            target_scale = float(max(abs(y_true.mean()), eps))
            bias_err = float((preds.mean() - y_true.mean()) / target_scale)
            bias_scale = float(np.sqrt(bias_err * bias_err + eps * eps))
            bias_grad = rbias_lambda * bias_err / bias_scale / (n * target_scale)
            grad = grad + bias_grad

        return grad.astype(np.float32), np.maximum(hess, 1e-12).astype(np.float32)

    return _obj


def train_one_fold(
    step: int,
    seed: int,
    Xtr: pd.DataFrame,
    ytr: pd.Series,
    Xvl: pd.DataFrame,
    yvl: pd.Series,
    params: Dict[str, object],
    cfg: Config,
    cat_features_lgb: List[str],
    fold_label: str,
) -> Optional[Tuple[lgb.Booster, np.ndarray, np.ndarray, pd.DataFrame]]:
    ok_tr = ytr.notna()
    ok_vl = yvl.notna()
    if ok_tr.sum() == 0 or ok_vl.sum() == 0:
        return None

    ds_tr = make_dataset(Xtr.loc[ok_tr], ytr.loc[ok_tr], cat_features_lgb)
    ds_vl = make_dataset(Xvl.loc[ok_vl], yvl.loc[ok_vl], cat_features_lgb)

    p = dict(params)
    p["seed"] = seed
    p["feature_fraction_seed"] = seed
    p["bagging_seed"] = seed
    p["data_random_seed"] = seed

    t0 = time.time()
    if cfg.use_score_eval:
        p["metric"] = "None"
    if cfg.use_custom_wape_objective:
        # Заменяем встроенный MAE гладким суррогатом метрики соревнования.
        p["objective"] = make_smoothed_wape_objective(cfg.wape_smooth_eps, cfg.rbias_lambda)
    booster = lgb.train(
        p,
        ds_tr,
        num_boost_round=cfg.n_rounds,
        valid_sets=[ds_vl],
        feval=competition_feval if cfg.use_score_eval else None,
        callbacks=[lgb.early_stopping(cfg.early_stop, first_metric_only=True, verbose=False), lgb.log_evaluation(period=0)],
    )
    elapsed = time.time() - t0

    pred = np.maximum(booster.predict(Xvl.loc[ok_vl]), 0.0)
    true = yvl.loc[ok_vl].to_numpy()
    mae = float(np.mean(np.abs(pred - true)))
    score = compute_metrics(true, pred)["score"]
    print(f"    seed={seed} step={step} {fold_label}: iter={booster.best_iteration} MAE={mae:.3f} SCORE={score:.4f} ({elapsed:.1f}s)")

    imp = pd.DataFrame({
        "feature": booster.feature_name(),
        "gain": booster.feature_importance(importance_type="gain"),
        "split": booster.feature_importance(importance_type="split"),
        "step": step,
        "seed": seed,
        "fold": fold_label,
    })
    return booster, true, pred, imp


class TrainResult:
    def __init__(self):
        self.models: Dict[int, List[lgb.Booster]] = {}
        self.val_preds: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
        self.val_indices: Dict[int, np.ndarray] = {}
        self.importances: List[pd.DataFrame] = []
        self.seed_score_raw: Optional[float] = None
        self.seed_score_adj: Optional[float] = None
        self.seed_rbias_raw: Optional[float] = None


def train_seed_models(
    seed: int,
    sup_df: pd.DataFrame,
    feature_cols: List[str],
    base_params: Dict[str, object],
    cfg: Config,
    cat_features_lgb: List[str],
    is_train: pd.Series,
    is_val: pd.Series,
) -> TrainResult:
    result = TrainResult()

    if cfg.accuracy_first:
        folds = time_splits(sup_df, cfg.n_folds, cfg.val_days)
        for step in range(1, cfg.forecast_points + 1):
            tcol = f"target_step_{step}"
            if tcol not in sup_df.columns:
                continue
            step_params = get_step_params(step, base_params, cfg)
            boosters: List[lgb.Booster] = []
            ys: List[np.ndarray] = []
            ps: List[np.ndarray] = []
            for fold_i, (tr_idx, vl_idx) in enumerate(folds, 1):
                Xtr = sup_df.loc[tr_idx, feature_cols]
                ytr = sup_df.loc[tr_idx, tcol]
                Xvl = sup_df.loc[vl_idx, feature_cols].copy()
                yvl = sup_df.loc[vl_idx, tcol]

                Xtr = apply_step_time_alignment(Xtr, sup_df.loc[tr_idx, "timestamp"], step)
                Xvl = apply_step_time_alignment(Xvl, sup_df.loc[vl_idx, "timestamp"], step)
                if cfg.use_step_lag_alignment:
                    Xtr = apply_step_lag_alignment(Xtr, step)
                    Xvl = apply_step_lag_alignment(Xvl, step)
                
                if cfg.use_stress_test:
                    status_cols = [c for c in feature_cols if "status_" in c]
                    if status_cols:
                        last_rows = sup_df.loc[tr_idx].groupby("route_id").tail(1).set_index("route_id")
                        route_ids = sup_df.loc[vl_idx, "route_id"].values
                        for col in status_cols:
                            if col in last_rows.columns:
                                Xvl[col] = last_rows.reindex(route_ids)[col].fillna(0.0).to_numpy(dtype=np.float32)

                out = train_one_fold(step, seed, Xtr, ytr, Xvl, yvl, step_params, cfg, cat_features_lgb, f"fold{fold_i}")
                if out is None:
                    continue
                bst, yt, yp, imp = out
                boosters.append(bst)
                ys.append(yt)
                ps.append(yp)
                result.importances.append(imp)
            if boosters:
                result.models[step] = boosters
                result.val_preds[step] = (np.concatenate(ys), np.concatenate(ps))
    else:
        for step in range(1, cfg.forecast_points + 1):
            tcol = f"target_step_{step}"
            if tcol not in sup_df.columns:
                continue
            step_params = get_step_params(step, base_params, cfg)
            Xtr = sup_df.loc[is_train, feature_cols]
            ytr = sup_df.loc[is_train, tcol]
            Xvl = sup_df.loc[is_val, feature_cols].copy()
            yvl = sup_df.loc[is_val, tcol]

            Xtr = apply_step_time_alignment(Xtr, sup_df.loc[is_train, "timestamp"], step)
            Xvl = apply_step_time_alignment(Xvl, sup_df.loc[is_val, "timestamp"], step)
            if cfg.use_step_lag_alignment:
                Xtr = apply_step_lag_alignment(Xtr, step)
                Xvl = apply_step_lag_alignment(Xvl, step)

            if cfg.use_stress_test:
                status_cols = [c for c in feature_cols if "status_" in c]
                if status_cols:
                    last_rows = sup_df.loc[is_train].groupby("route_id").tail(1).set_index("route_id")
                    route_ids = sup_df.loc[is_val, "route_id"].values
                    for col in status_cols:
                        if col in last_rows.columns:
                            Xvl[col] = last_rows.reindex(route_ids)[col].fillna(0.0).to_numpy(dtype=np.float32)

            out = train_one_fold(step, seed, Xtr, ytr, Xvl, yvl, step_params, cfg, cat_features_lgb, "holdout")
            if out is None:
                continue
            bst, yt, yp, imp = out
            idx_ok = yvl.loc[yvl.notna()].index.to_numpy()
            result.models[step] = [bst]
            result.val_preds[step] = (yt, yp)
            result.val_indices[step] = idx_ok
            result.importances.append(imp)

    return result


# ============================================================================
# Смещение / важность / отсечение признаков
# ============================================================================

def compute_step_bias(val_preds: Dict[int, Tuple[np.ndarray, np.ndarray]], cfg: Config) -> Dict[object, float]:
    all_true: List[np.ndarray] = []
    all_pred: List[np.ndarray] = []
    step_bias: Dict[object, float] = {}

    for step in sorted(val_preds):
        yt, yp = val_preds[step]
        step_bias[step] = safe_ratio(float(yt.sum()), float(yp.sum()), cfg.bias_clip_low, cfg.bias_clip_high)
        all_true.append(yt)
        all_pred.append(yp)

    if all_true:
        yt_all = np.concatenate(all_true)
        yp_all = np.concatenate(all_pred)
        step_bias["global"] = safe_ratio(float(yt_all.sum()), float(yp_all.sum()), cfg.bias_clip_low, cfg.bias_clip_high)
    else:
        step_bias["global"] = 1.0
    return step_bias


def aggregate_importance(importance_frames: List[pd.DataFrame]) -> pd.DataFrame:
    if not importance_frames:
        return pd.DataFrame(columns=["feature", "gain", "split", "gain_mean", "split_mean"])
    imp = pd.concat(importance_frames, ignore_index=True)
    agg = (
        imp.groupby("feature", as_index=False)
        .agg(gain=("gain", "sum"), split=("split", "sum"), gain_mean=("gain", "mean"), split_mean=("split", "mean"))
        .sort_values(["gain", "split"], ascending=False)
        .reset_index(drop=True)
    )
    return agg


def select_pruned_features(importance_df: pd.DataFrame, feature_cols: List[str], cfg: Config) -> List[str]:
    if importance_df.empty:
        return feature_cols
    ranked = importance_df[importance_df["feature"].isin(feature_cols)].copy()
    ranked = ranked.sort_values("gain", ascending=False)
    keep_count = max(cfg.prune_min_keep, min(cfg.prune_topk, len(ranked)))
    keep = ranked.head(keep_count)["feature"].tolist()

    # Всегда сохраняем ключевые сигналы по маршруту/времени.
    must_keep = [c for c in [
        "route_id", "office_from_id", "hour", "half_hour", "dayofweek", "is_weekend",
        "status_total", "status_mean", "route_mean", "route_hh_mean", "route_dow_hh_mean"
    ] if c in feature_cols]
    out = list(dict.fromkeys(must_keep + keep))
    return [c for c in feature_cols if c in out]


# ============================================================================
# Валидация / предсказание
# ============================================================================

def flatten_val_preds(val_preds: Dict[int, Tuple[np.ndarray, np.ndarray]]) -> Tuple[np.ndarray, np.ndarray]:
    if not val_preds:
        return np.array([], dtype=np.float32), np.array([], dtype=np.float32)
    y_true = np.concatenate([np.asarray(val_preds[s][0]) for s in sorted(val_preds)])
    y_pred = np.concatenate([np.asarray(val_preds[s][1]) for s in sorted(val_preds)])
    return y_true, y_pred


def build_time_holdout_masks(
    val_preds: Dict[int, Tuple[np.ndarray, np.ndarray]],
    val_indices: Dict[int, np.ndarray],
    sup_df: pd.DataFrame,
    holdout_frac: float,
    min_rows: int,
) -> Tuple[Dict[int, np.ndarray], Optional[pd.Timestamp]]:
    if not val_preds or not val_indices:
        return {}, None
    holdout_frac = float(np.clip(holdout_frac, 0.0, 0.8))
    if holdout_frac <= 0.0:
        return {}, None

    per_step_ts: Dict[int, np.ndarray] = {}
    ts_parts: List[np.ndarray] = []
    for step, (yt, _) in val_preds.items():
        idx = val_indices.get(step)
        if idx is None or len(idx) != len(yt):
            continue
        ts_step = pd.to_datetime(sup_df.loc[idx, "timestamp"]).to_numpy()
        per_step_ts[step] = ts_step
        ts_parts.append(ts_step)

    if not ts_parts:
        return {}, None

    all_ts = np.concatenate(ts_parts)
    if len(all_ts) < 2 * max(int(min_rows), 1):
        return {}, None

    unique_ts = np.unique(all_ts)
    if len(unique_ts) < 4:
        return {}, None

    cut_i = int(np.floor((1.0 - holdout_frac) * len(unique_ts)))
    cut_i = int(np.clip(cut_i, 1, len(unique_ts) - 1))
    cutoff = unique_ts[cut_i - 1]

    masks: Dict[int, np.ndarray] = {}
    n_cal = 0
    n_hold = 0
    for step, ts_step in per_step_ts.items():
        hold_mask = ts_step > cutoff
        cal_mask = ~hold_mask
        if int(hold_mask.sum()) == 0 or int(cal_mask.sum()) == 0:
            continue
        masks[step] = hold_mask
        n_hold += int(hold_mask.sum())
        n_cal += int(cal_mask.sum())

    if n_hold < int(min_rows) or n_cal < int(min_rows):
        return {}, None

    return masks, pd.Timestamp(cutoff)


def split_val_preds_by_masks(
    val_preds: Dict[int, Tuple[np.ndarray, np.ndarray]],
    holdout_masks: Dict[int, np.ndarray],
    take_holdout: bool,
) -> Dict[int, Tuple[np.ndarray, np.ndarray]]:
    if not val_preds:
        return {}
    if not holdout_masks:
        return {} if take_holdout else val_preds

    out: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    for step, (yt, yp) in val_preds.items():
        mask = holdout_masks.get(step)
        if mask is None:
            if not take_holdout:
                out[step] = (np.asarray(yt), np.asarray(yp))
            continue
        if len(mask) != len(yt):
            if not take_holdout:
                out[step] = (np.asarray(yt), np.asarray(yp))
            continue

        sel = mask if take_holdout else ~mask
        if int(np.asarray(sel).sum()) == 0:
            continue
        out[step] = (np.asarray(yt)[sel], np.asarray(yp)[sel])
    return out


def finalize_val_preds(
    val_model_preds: Dict[int, Tuple[np.ndarray, np.ndarray]],
    val_base_preds: Dict[int, Tuple[np.ndarray, np.ndarray]],
    blend_weight_model: float,
    blend_weight_by_step: Optional[Dict[int, float]],
    global_k: float,
    hist_maps: Dict[str, object],
    cfg: Config,
    use_hist_blend: bool,
) -> Dict[int, Tuple[np.ndarray, np.ndarray]]:
    out: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    for step, (yt, yp_model) in val_model_preds.items():
        yp_mix = np.asarray(yp_model, dtype=np.float32)
        if use_hist_blend and step in val_base_preds:
            yp_base = np.asarray(val_base_preds[step][1], dtype=np.float32)
            w_step = blend_weight_by_step.get(step, blend_weight_model) if blend_weight_by_step else blend_weight_model
            yp_mix = w_step * yp_mix + (1.0 - w_step) * yp_base
        yp_final = clip_predictions(yp_mix * float(global_k), None, hist_maps, cfg)
        out[step] = (np.asarray(yt, dtype=np.float32), yp_final)
    return out

def compute_seed_weights(seed_results: Dict[int, TrainResult]) -> Dict[int, float]:
    raw: Dict[int, float] = {}
    if not seed_results:
        return raw
    for seed, res in seed_results.items():
        score = res.seed_score_adj if res.seed_score_adj is not None else res.seed_score_raw
        rbias = res.seed_rbias_raw if res.seed_rbias_raw is not None else 0.0
        if score is None:
            raw[seed] = 1.0
        else:
            raw[seed] = 1.0 / max(score + 0.25 * rbias, 1e-6)
    total = sum(raw.values()) or 1.0
    return {seed: value / total for seed, value in raw.items()}


def combine_seed_val_preds(seed_results: Dict[int, TrainResult], seed_weights: Optional[Dict[int, float]] = None) -> Dict[int, Tuple[np.ndarray, np.ndarray]]:
    combined: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    steps = sorted({step for res in seed_results.values() for step in res.val_preds})
    for step in steps:
        pred_arrays = []
        weights = []
        y_ref = None
        for seed, res in seed_results.items():
            if step not in res.val_preds:
                continue
            yt, yp = res.val_preds[step]
            if y_ref is None:
                y_ref = yt
            else:
                if len(y_ref) != len(yt) or not np.allclose(y_ref, yt):
                    raise ValueError(f"Validation targets mismatch across seeds for step {step}")
            pred_arrays.append(yp)
            weights.append((seed_weights or {}).get(seed, 1.0))
        if y_ref is not None and pred_arrays:
            w = np.asarray(weights, dtype=float)
            w = w / np.maximum(w.sum(), 1e-12)
            combined[step] = (y_ref, np.average(np.vstack(pred_arrays), axis=0, weights=w))
    return combined


def summarize_validation(val_preds: Dict[int, Tuple[np.ndarray, np.ndarray]], label: str) -> Tuple[Dict[str, float], pd.DataFrame]:
    rows = []
    all_true: List[np.ndarray] = []
    all_pred: List[np.ndarray] = []

    print(f"\nValidation summary [{label}]:")
    for step in sorted(val_preds):
        yt, yp = val_preds[step]
        m = compute_metrics(yt, yp)
        rows.append({"step": step, **m})
        all_true.append(yt)
        all_pred.append(yp)
        print(f"  step={step:2d} WAPE={m['wape']:.4f} |RBias|={m['rbias']:.5f} Score={m['score']:.4f}")

    if not all_true:
        raise RuntimeError("No validation predictions were produced.")

    overall = compute_metrics(np.concatenate(all_true), np.concatenate(all_pred))
    print(f"  OVERALL WAPE={overall['wape']:.4f} |RBias|={overall['rbias']:.5f} SCORE={overall['score']:.6f}")
    return overall, pd.DataFrame(rows)


def apply_bias_to_val_preds(
    val_preds: Dict[int, Tuple[np.ndarray, np.ndarray]],
    step_bias: Dict[object, float],
    use_step_bias: bool,
) -> Dict[int, Tuple[np.ndarray, np.ndarray]]:
    out: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    for step, (yt, yp) in val_preds.items():
        ratio = step_bias.get(step, step_bias.get("global", 1.0)) if use_step_bias else step_bias.get("global", 1.0)
        out[step] = (yt, np.maximum(yp * ratio, 0.0))
    return out


def compute_global_k(y_true: np.ndarray, y_pred: np.ndarray, cfg: Config) -> float:
    denom = float(np.maximum(y_pred.sum(), 1e-9))
    k = float(y_true.sum() / denom)
    if cfg.force_global_k:
        k = float(np.clip(k, cfg.k_clip_low, cfg.k_clip_high))
    else:
        k = 1.0
    return k


def compute_step_k_map(val_preds: Dict[int, Tuple[np.ndarray, np.ndarray]], cfg: Config) -> Dict[int, float]:
    out: Dict[int, float] = {}
    for step, (yt, yp) in val_preds.items():
        out[step] = safe_ratio(float(yt.sum()), float(yp.sum()), cfg.step_k_clip_low, cfg.step_k_clip_high)
    return out


def apply_step_k_to_preds(
    val_preds: Dict[int, Tuple[np.ndarray, np.ndarray]],
    step_k_map: Dict[int, float],
) -> Dict[int, Tuple[np.ndarray, np.ndarray]]:
    out: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    for step, (yt, yp) in val_preds.items():
        out[step] = (yt, np.maximum(yp * float(step_k_map.get(step, 1.0)), 0.0))
    return out


def apply_recursive_smoothing_to_val_preds(
    val_preds: Dict[int, Tuple[np.ndarray, np.ndarray]],
    val_indices: Dict[int, np.ndarray],
    sup_df: pd.DataFrame,
    cfg: Config,
) -> Dict[int, Tuple[np.ndarray, np.ndarray]]:
    if not cfg.use_recursive_smoothing:
        return val_preds

    out: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    prev_by_route: Dict[int, float] = {}
    for step in sorted(val_preds):
        yt, yp = val_preds[step]
        yp_cur = np.asarray(yp, dtype=np.float32)
        idx = val_indices.get(step)
        if idx is not None and len(idx) == len(yp_cur):
            route_ids = sup_df.loc[idx, "route_id"].to_numpy(dtype=np.int32)
            if step >= cfg.recursive_start_step and prev_by_route:
                prev = pd.Series(prev_by_route).reindex(route_ids).to_numpy(dtype=np.float32)
                miss = np.isnan(prev)
                if miss.any():
                    prev[miss] = yp_cur[miss]
                w = float(np.clip(cfg.recursive_direct_weight, 0.0, 1.0))
                yp_cur = w * yp_cur + (1.0 - w) * prev
            prev_by_route = {int(r): float(p) for r, p in zip(route_ids, yp_cur)}
        out[step] = (yt, np.maximum(yp_cur, 0.0))
    return out


def build_hist_baseline(
    route_ids: np.ndarray,
    timestamps: pd.Series,
    office_ids: Optional[np.ndarray],
    hist_maps: Dict[str, object],
) -> np.ndarray:
    global_mean = float(hist_maps.get("global_mean", 0.0))
    route_ids = np.asarray(route_ids)
    ts = pd.to_datetime(timestamps)
    hh = (ts.dt.hour * 2 + ts.dt.minute // 30).astype(np.int16).to_numpy()
    dow = ts.dt.dayofweek.astype(np.int8).to_numpy()

    route_mean_series = hist_maps.get("route_mean", pd.Series(dtype=np.float32))
    route_hh_series = hist_maps.get("route_hh_mean", pd.Series(dtype=np.float32))
    route_dow_hh_series = hist_maps.get("route_dow_hh_mean", pd.Series(dtype=np.float32))

    route_mean = route_mean_series.reindex(route_ids).fillna(global_mean)

    idx_hh = pd.MultiIndex.from_arrays([route_ids, hh])
    route_hh = route_hh_series.reindex(idx_hh)
    route_hh = route_hh.fillna(pd.Series(route_mean.to_numpy(dtype=np.float32), index=route_hh.index))

    idx_dhh = pd.MultiIndex.from_arrays([route_ids, dow, hh])
    route_dhh = route_dow_hh_series.reindex(idx_dhh)
    route_dhh = route_dhh.fillna(pd.Series(route_hh.to_numpy(dtype=np.float32), index=route_dhh.index))

    base = route_dhh.to_numpy(dtype=np.float32)

    if office_ids is not None:
        office_ids = np.asarray(office_ids)
        office_mean_series = hist_maps.get("office_mean", pd.Series(dtype=np.float32))
        office_hh_series = hist_maps.get("office_hh_mean", pd.Series(dtype=np.float32))
        office_dow_hh_series = hist_maps.get("office_dow_hh_mean", pd.Series(dtype=np.float32))
        if isinstance(office_mean_series, pd.Series) and not office_mean_series.empty:
            off_mean = office_mean_series.reindex(office_ids).fillna(global_mean)
            off_hh_idx = pd.MultiIndex.from_arrays([office_ids, hh])
            off_hh = office_hh_series.reindex(off_hh_idx)
            off_hh = off_hh.fillna(pd.Series(off_mean.to_numpy(dtype=np.float32), index=off_hh.index))
            off_dhh_idx = pd.MultiIndex.from_arrays([office_ids, dow, hh])
            off_dhh = office_dow_hh_series.reindex(off_dhh_idx)
            off_dhh = off_dhh.fillna(pd.Series(off_hh.to_numpy(dtype=np.float32), index=off_dhh.index))
            base = 0.85 * base + 0.15 * off_dhh.to_numpy(dtype=np.float32)

    return np.maximum(base, 0.0)


def build_val_baseline_preds(
    sup_df: pd.DataFrame,
    val_indices: Dict[int, np.ndarray],
    val_preds: Dict[int, Tuple[np.ndarray, np.ndarray]],
    hist_maps_train: Dict[str, object],
) -> Dict[int, Tuple[np.ndarray, np.ndarray]]:
    out: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    for step, (yt, _) in val_preds.items():
        idx = val_indices.get(step)
        if idx is None:
            continue
        if len(idx) != len(yt):
            continue
        rows = sup_df.loc[idx]
        future_ts = rows["timestamp"] + pd.to_timedelta(30 * step, unit="m")
        office_ids = rows["office_from_id"].to_numpy() if "office_from_id" in rows.columns else None
        yb = build_hist_baseline(rows["route_id"].to_numpy(), future_ts, office_ids, hist_maps_train)
        out[step] = (yt, yb)
    return out


def optimize_blend_and_k(
    val_model_preds: Dict[int, Tuple[np.ndarray, np.ndarray]],
    val_base_preds: Dict[int, Tuple[np.ndarray, np.ndarray]],
    cfg: Config,
) -> Tuple[float, float, float]:
    model_parts: List[np.ndarray] = []
    base_parts: List[np.ndarray] = []
    true_parts: List[np.ndarray] = []

    for step in sorted(val_model_preds):
        if step not in val_base_preds:
            continue
        yt_m, yp_m = val_model_preds[step]
        yt_b, yp_b = val_base_preds[step]
        if len(yt_m) != len(yt_b) or not np.allclose(yt_m, yt_b):
            continue
        model_parts.append(yp_m)
        base_parts.append(yp_b)
        true_parts.append(yt_m)

    if not true_parts:
        return 1.0, 1.0, np.inf

    y_true = np.concatenate(true_parts)
    y_model = np.concatenate(model_parts)
    y_base = np.concatenate(base_parts)

    best_w, best_k = 1.0, compute_global_k(y_true, y_model, cfg)
    best_pred = np.maximum(y_model * best_k, 0.0)
    best_score = compute_metrics(y_true, best_pred)["score"]

    grid = np.linspace(cfg.blend_grid_min, cfg.blend_grid_max, max(cfg.blend_grid_steps, 2))
    for w in grid:
        blended = w * y_model + (1.0 - w) * y_base
        k = compute_global_k(y_true, blended, cfg)
        pred = np.maximum(blended * k, 0.0)
        score = compute_metrics(y_true, pred)["score"]
        if score < best_score:
            best_w, best_k, best_score = float(w), float(k), float(score)

    return best_w, best_k, float(best_score)


def apply_stepwise_blend(
    val_model_preds: Dict[int, Tuple[np.ndarray, np.ndarray]],
    val_base_preds: Dict[int, Tuple[np.ndarray, np.ndarray]],
    step_weights: Dict[int, float],
) -> Dict[int, Tuple[np.ndarray, np.ndarray]]:
    out: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    for step, (yt, ym) in val_model_preds.items():
        if step not in val_base_preds:
            out[step] = (yt, ym)
            continue
        yb = val_base_preds[step][1]
        w = float(step_weights.get(step, 1.0))
        out[step] = (yt, w * ym + (1.0 - w) * yb)
    return out


def optimize_stepwise_blend_and_k(
    val_model_preds: Dict[int, Tuple[np.ndarray, np.ndarray]],
    val_base_preds: Dict[int, Tuple[np.ndarray, np.ndarray]],
    cfg: Config,
) -> Tuple[Dict[int, float], float, float]:
    common_steps = [s for s in sorted(val_model_preds) if s in val_base_preds]
    if not common_steps:
        all_true = np.concatenate([yt for yt, _ in val_model_preds.values()])
        all_pred = np.concatenate([yp for _, yp in val_model_preds.values()])
        k = compute_global_k(all_true, all_pred, cfg)
        score = compute_metrics(all_true, np.maximum(all_pred * k, 0.0))["score"]
        return {}, k, float(score)

    grid = np.linspace(0.0, 1.0, max(cfg.step_blend_grid_steps, 3))
    weights: Dict[int, float] = {s: 1.0 for s in common_steps}

    def _overall_score(local_weights: Dict[int, float]) -> Tuple[float, float]:
        blended = apply_stepwise_blend(val_model_preds, val_base_preds, local_weights)
        all_true = np.concatenate([yt for yt, _ in blended.values()])
        all_pred = np.concatenate([yp for _, yp in blended.values()])
        k_local = compute_global_k(all_true, all_pred, cfg)
        score_local = compute_metrics(all_true, np.maximum(all_pred * k_local, 0.0))["score"]
        return float(score_local), float(k_local)

    best_score, best_k = _overall_score(weights)

    for _ in range(max(cfg.step_blend_cd_iters, 1)):
        improved = False
        for step in common_steps:
            cur_w = weights[step]
            cur_best_w = cur_w
            cur_best_score = best_score
            cur_best_k = best_k
            for w in grid:
                weights[step] = float(w)
                score_try, k_try = _overall_score(weights)
                if score_try < cur_best_score:
                    cur_best_score = score_try
                    cur_best_w = float(w)
                    cur_best_k = k_try
            weights[step] = cur_best_w
            if cur_best_score < best_score:
                best_score = cur_best_score
                best_k = cur_best_k
                improved = True
        if not improved:
            break

    return weights, best_k, best_score


def map_series_with_fallback(index: pd.Index, primary: pd.Series, secondary: pd.Series, fallback_value: float) -> np.ndarray:
    vals = primary.reindex(index)
    if secondary is not None:
        vals = vals.fillna(secondary.reindex([i[0] if isinstance(i, tuple) else i for i in index]).values if isinstance(index, pd.MultiIndex) else secondary.reindex(index))
    return vals.fillna(fallback_value).to_numpy(dtype=np.float32)


def clip_predictions(preds: np.ndarray, route_ids: Optional[np.ndarray], hist_maps: Dict[str, object], cfg: Config) -> np.ndarray:
    preds = np.maximum(preds, 0.0)
    if not cfg.use_clipping:
        return preds
    global_hi = float(hist_maps.get("global_clip_high", np.inf))
    if route_ids is None or "route_clip_high" not in hist_maps:
        return np.clip(preds, 0.0, global_hi)
    route_hi = hist_maps["route_clip_high"].reindex(route_ids).fillna(global_hi).to_numpy(dtype=np.float32)
    route_hi = np.maximum(route_hi, 1.0)
    return np.minimum(np.maximum(preds, 0.0), route_hi)


def build_step_test_matrix(
    step_test: pd.DataFrame,
    feature_cols: List[str],
    last_rows: pd.DataFrame,
    route_office: pd.Series,
    hist_maps: Dict[str, object],
) -> pd.DataFrame:
    route_ids = step_test["route_id"].values
    ts = step_test["timestamp"]

    sf = pd.DataFrame(index=step_test.index)
    for col in feature_cols:
        if col == "route_id":
            sf[col] = route_ids
        elif col == "office_from_id":
            sf[col] = route_office.reindex(route_ids).fillna(-1).to_numpy(dtype=np.int32)
        elif col == "hour":
            sf[col] = ts.dt.hour.astype(np.int8).values
        elif col == "half_hour":
            sf[col] = (ts.dt.hour * 2 + ts.dt.minute // 30).astype(np.int8).values
        elif col == "dayofweek":
            sf[col] = ts.dt.dayofweek.astype(np.int8).values
        elif col == "day":
            sf[col] = ts.dt.day.astype(np.int8).values
        elif col == "is_weekend":
            sf[col] = (ts.dt.dayofweek >= 5).astype(np.int8).values
        elif col in {"hour_sin", "hour_cos", "hour_sin2", "hour_cos2", "hour_sin3", "hour_cos3", "hh_sin", "hh_cos", "hh_sin2", "hh_cos2", "dow_sin", "dow_cos", "dow_sin2", "dow_cos2", "hweek_sin", "hweek_cos", "hweek_sin2", "hweek_cos2"}:
            hour_frac = (ts.dt.hour + ts.dt.minute / 60.0).astype(np.float32)
            hh_slot = (ts.dt.hour * 2 + ts.dt.minute // 30).astype(np.float32)
            dow = ts.dt.dayofweek.astype(np.float32)
            hweek = (ts.dt.dayofweek * 48 + ts.dt.hour * 2 + ts.dt.minute // 30).astype(np.float32)
            if col == "hour_sin":
                sf[col] = np.sin(2 * np.pi * hour_frac / 24.0).astype(np.float32).values
            elif col == "hour_cos":
                sf[col] = np.cos(2 * np.pi * hour_frac / 24.0).astype(np.float32).values
            elif col == "hour_sin2":
                sf[col] = np.sin(4 * np.pi * hour_frac / 24.0).astype(np.float32).values
            elif col == "hour_cos2":
                sf[col] = np.cos(4 * np.pi * hour_frac / 24.0).astype(np.float32).values
            elif col == "hour_sin3":
                sf[col] = np.sin(6 * np.pi * hour_frac / 24.0).astype(np.float32).values
            elif col == "hour_cos3":
                sf[col] = np.cos(6 * np.pi * hour_frac / 24.0).astype(np.float32).values
            elif col == "hh_sin":
                sf[col] = np.sin(2 * np.pi * hh_slot / 48.0).astype(np.float32).values
            elif col == "hh_cos":
                sf[col] = np.cos(2 * np.pi * hh_slot / 48.0).astype(np.float32).values
            elif col == "hh_sin2":
                sf[col] = np.sin(4 * np.pi * hh_slot / 48.0).astype(np.float32).values
            elif col == "hh_cos2":
                sf[col] = np.cos(4 * np.pi * hh_slot / 48.0).astype(np.float32).values
            elif col == "dow_sin":
                sf[col] = np.sin(2 * np.pi * dow / 7.0).astype(np.float32).values
            elif col == "dow_cos":
                sf[col] = np.cos(2 * np.pi * dow / 7.0).astype(np.float32).values
            elif col == "dow_sin2":
                sf[col] = np.sin(4 * np.pi * dow / 7.0).astype(np.float32).values
            elif col == "dow_cos2":
                sf[col] = np.cos(4 * np.pi * dow / 7.0).astype(np.float32).values
            elif col == "hweek_sin":
                sf[col] = np.sin(2 * np.pi * hweek / 336.0).astype(np.float32).values
            elif col == "hweek_cos":
                sf[col] = np.cos(2 * np.pi * hweek / 336.0).astype(np.float32).values
            elif col == "hweek_sin2":
                sf[col] = np.sin(4 * np.pi * hweek / 336.0).astype(np.float32).values
            elif col == "hweek_cos2":
                sf[col] = np.cos(4 * np.pi * hweek / 336.0).astype(np.float32).values
        elif col == "route_mean":
            idx = pd.Index(route_ids)
            sf[col] = hist_maps["route_mean"].reindex(idx).fillna(hist_maps["global_mean"]).to_numpy(dtype=np.float32)
        elif col == "route_hh_mean":
            idx = pd.MultiIndex.from_arrays([route_ids, (ts.dt.hour * 2 + ts.dt.minute // 30).astype(np.int8).values])
            primary = hist_maps["route_hh_mean"].reindex(idx)
            fallback = hist_maps["route_mean"].reindex(route_ids).fillna(hist_maps["global_mean"]).to_numpy(dtype=np.float32)
            sf[col] = primary.fillna(pd.Series(fallback, index=primary.index)).to_numpy(dtype=np.float32)
        elif col == "route_dow_hh_mean":
            idx = pd.MultiIndex.from_arrays([route_ids, ts.dt.dayofweek.astype(np.int8).values, (ts.dt.hour * 2 + ts.dt.minute // 30).astype(np.int8).values])
            primary = hist_maps["route_dow_hh_mean"].reindex(idx)
            hh_idx = pd.MultiIndex.from_arrays([route_ids, (ts.dt.hour * 2 + ts.dt.minute // 30).astype(np.int8).values])
            fallback = hist_maps["route_hh_mean"].reindex(hh_idx).fillna(hist_maps["global_mean"]).to_numpy(dtype=np.float32)
            sf[col] = primary.fillna(pd.Series(fallback, index=primary.index)).to_numpy(dtype=np.float32)
        elif col == "office_mean":
            office_ids = route_office.reindex(route_ids).fillna(-1).to_numpy(dtype=np.int32)
            idx = pd.Index(office_ids)
            sf[col] = hist_maps.get("office_mean", pd.Series(dtype=np.float32)).reindex(idx).fillna(hist_maps["global_mean"]).to_numpy(dtype=np.float32)
        elif col == "office_hh_mean":
            office_ids = route_office.reindex(route_ids).fillna(-1).to_numpy(dtype=np.int32)
            idx = pd.MultiIndex.from_arrays([office_ids, (ts.dt.hour * 2 + ts.dt.minute // 30).astype(np.int8).values])
            primary = hist_maps.get("office_hh_mean", pd.Series(dtype=np.float32)).reindex(idx)
            fallback = hist_maps.get("office_mean", pd.Series(dtype=np.float32)).reindex(office_ids).fillna(hist_maps["global_mean"]).to_numpy(dtype=np.float32)
            sf[col] = primary.fillna(pd.Series(fallback, index=primary.index)).to_numpy(dtype=np.float32)
        elif col == "office_dow_hh_mean":
            office_ids = route_office.reindex(route_ids).fillna(-1).to_numpy(dtype=np.int32)
            idx = pd.MultiIndex.from_arrays([office_ids, ts.dt.dayofweek.astype(np.int8).values, (ts.dt.hour * 2 + ts.dt.minute // 30).astype(np.int8).values])
            primary = hist_maps.get("office_dow_hh_mean", pd.Series(dtype=np.float32)).reindex(idx)
            hh_idx = pd.MultiIndex.from_arrays([office_ids, (ts.dt.hour * 2 + ts.dt.minute // 30).astype(np.int8).values])
            fallback = hist_maps.get("office_hh_mean", pd.Series(dtype=np.float32)).reindex(hh_idx).fillna(hist_maps["global_mean"]).to_numpy(dtype=np.float32)
            sf[col] = primary.fillna(pd.Series(fallback, index=primary.index)).to_numpy(dtype=np.float32)
        elif col == "office_roll_24h":
            office_ids = route_office.reindex(route_ids).fillna(-1).to_numpy(dtype=np.int32)
            sf[col] = hist_maps.get("office_recent_24h", pd.Series(dtype=np.float32)).reindex(office_ids).fillna(hist_maps["global_mean"]).to_numpy(dtype=np.float32)
        elif col == "office_roll_7d":
            office_ids = route_office.reindex(route_ids).fillna(-1).to_numpy(dtype=np.int32)
            sf[col] = hist_maps.get("office_recent_7d", pd.Series(dtype=np.float32)).reindex(office_ids).fillna(hist_maps["global_mean"]).to_numpy(dtype=np.float32)
        else:
            if col in last_rows.columns:
                sf[col] = last_rows.reindex(route_ids)[col].fillna(0.0).to_numpy(dtype=np.float32)
            else:
                sf[col] = 0.0
    return sf[feature_cols]


def predict_test(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: List[str],
    seed_results: Dict[int, TrainResult],
    seed_weights: Dict[int, float],
    step_bias: Dict[object, float],
    blend_weight_model: float,
    blend_weight_by_step: Optional[Dict[int, float]],
    global_k: float,
    step_k_map: Optional[Dict[int, float]],
    cfg: Config,
    hist_maps: Dict[str, object],
) -> pd.DataFrame:
    last_rows = train_df.groupby("route_id").tail(1).set_index("route_id")
    if "office_from_id" in train_df.columns:
        route_office = train_df.drop_duplicates("route_id").set_index("route_id")["office_from_id"]
    else:
        route_office = pd.Series(dtype=np.int32)

    test_preds = []
    prev_by_route: Dict[int, float] = {}
    for step in range(1, cfg.forecast_points + 1):
        available = {seed: res for seed, res in seed_results.items() if step in res.models}
        if not available:
            continue
        step_mask = test_df.groupby("route_id").cumcount() == (step - 1)
        step_test = test_df.loc[step_mask].copy()
        if step_test.empty:
            continue

        X_step = build_step_test_matrix(step_test, feature_cols, last_rows, route_office, hist_maps)
        if cfg.use_step_lag_alignment:
            X_step = apply_step_lag_alignment(X_step, step)
        per_seed_preds = []
        per_seed_weights = []
        for seed, res in available.items():
            local_preds = np.mean([bst.predict(X_step) for bst in res.models[step]], axis=0)
            per_seed_preds.append(local_preds)
            per_seed_weights.append(seed_weights.get(seed, 1.0))
        w = np.asarray(per_seed_weights, dtype=float)
        w = w / np.maximum(w.sum(), 1e-12)
        preds_model = np.average(np.vstack(per_seed_preds), axis=0, weights=w)

        route_ids = step_test["route_id"].values
        office_ids = route_office.reindex(route_ids).fillna(-1).to_numpy(dtype=np.int32) if len(route_office) else None
        if cfg.use_hist_blend:
            preds_base = build_hist_baseline(route_ids, step_test["timestamp"], office_ids, hist_maps)
            w_step = blend_weight_by_step.get(step, blend_weight_model) if blend_weight_by_step is not None else blend_weight_model
            preds = w_step * preds_model + (1.0 - w_step) * preds_base
        else:
            preds = preds_model

        ratio = step_bias.get(step, step_bias.get("global", 1.0)) if cfg.use_step_bias else step_bias.get("global", 1.0)
        step_k = float((step_k_map or {}).get(step, 1.0))
        preds = preds * ratio * global_k * step_k

        if cfg.use_recursive_smoothing and step >= cfg.recursive_start_step and prev_by_route:
            prev = pd.Series(prev_by_route).reindex(route_ids).to_numpy(dtype=np.float32)
            miss = np.isnan(prev)
            if miss.any():
                prev[miss] = preds[miss]
            w = float(np.clip(cfg.recursive_direct_weight, 0.0, 1.0))
            preds = w * preds + (1.0 - w) * prev

        preds = clip_predictions(preds, route_ids, hist_maps, cfg)
        prev_by_route = {int(r): float(p) for r, p in zip(route_ids, preds)}

        test_preds.append(pd.DataFrame({"id": step_test["id"].astype(int).values, "y_pred": preds}))

    if not test_preds:
        raise RuntimeError("No test predictions were produced.")

    submission = pd.concat(test_preds, ignore_index=True).sort_values("id").reset_index(drop=True)
    submission["id"] = submission["id"].astype(int)
    return submission


def make_submission_ensemble(paths: List[Path], out_path: Path, weights: Optional[List[float]] = None) -> pd.DataFrame:
    frames = [pd.read_csv(p).sort_values("id").reset_index(drop=True) for p in paths]
    if not frames:
        raise ValueError("No submission paths passed to ensemble")
    ids = frames[0]["id"].to_numpy()
    for i, df in enumerate(frames[1:], 1):
        if len(df) != len(frames[0]) or not np.array_equal(df["id"].to_numpy(), ids):
            raise ValueError(f"Submission mismatch at index {i}")
    if weights is None:
        weights = [1.0] * len(frames)
    w = np.asarray(weights, dtype=float)
    w = w / w.sum()
    preds = np.sum([df["y_pred"].to_numpy() * wi for df, wi in zip(frames, w)], axis=0)
    out = pd.DataFrame({"id": ids, "y_pred": preds})
    out.to_csv(out_path, index=False)
    return out


# ============================================================================
# Главная функция
# ============================================================================

def main() -> None:
    cfg = Config()
    dirs = ensure_dirs(cfg)
    run_id = timestamp_run_id()
    script_t0 = time.time()

    print("=" * 70)
    print("WildHack Team Track | stable enhanced solution")
    print(json.dumps({k: (str(v) if isinstance(v, Path) else v) for k, v in asdict(cfg).items()}, ensure_ascii=False, indent=2))

    print("\nLoading data...")
    t0 = time.time()
    train_df_raw, test_df = load_data(cfg)
    print(f"  Loaded in {time.time() - t0:.2f}s | train={train_df_raw.shape} test={test_df.shape}")

    label_encode_ids(train_df_raw, test_df, ["route_id", "office_from_id"])
    status_cols_all = [c for c in train_df_raw.columns if c.startswith("status_")]
    status_cols = status_cols_all if cfg.use_status_features else []
    if not cfg.use_status_features:
        print("  Blind mode: status_* features are disabled")

    base_params = get_base_lgb_params(cfg)
    device_params, backend_name, using_gpu = get_device_params(cfg, base_params)
    base_params.update(device_params)
    print(f"Device backend: {backend_name}")

    cat_features = [c for c in ["route_id", "office_from_id"] if c in train_df_raw.columns]
    cat_features_lgb = [] if using_gpu else cat_features

    train_cache = build_feature_cache_path(cfg)
    cache_ok = False
    required_cols = [f"target_step_{i}" for i in range(1, cfg.forecast_points + 1)]
    required_cols += ["hour", "half_hour", "dayofweek", "day", "hour_sin2", "hh_sin", "dow_sin2", "hweek_sin", "tlag_168", "tlag_504", "tlag_672", "tlag_1008"]
    if cfg.use_hist_agg:
        required_cols += ["route_mean", "route_hh_mean", "route_dow_hh_mean"]

    if train_cache.exists():
        try:
            import pyarrow.parquet as pq
            schema = pq.read_schema(train_cache)
            cache_ok = all(c in schema.names for c in required_cols)
        except Exception:
            cache_ok = False

    print("\nFeature engineering...")
    if cache_ok:
        t0 = time.time()
        train_df = pd.read_parquet(train_cache)
        print(f"  Loaded cache: {train_cache.name} in {time.time() - t0:.2f}s")
    else:
        t0 = time.time()
        train_df = add_features(train_df_raw, cfg, status_cols)
        try:
            train_df.to_parquet(train_cache, index=False)
            print(f"  Saved cache: {train_cache.name}")
        except Exception as exc:
            print(f"  Warning: could not save cache: {exc}")
        print(f"  Features built in {time.time() - t0:.1f}s")

    feature_cols = build_feature_cols(train_df, cfg)
    print(f"  {len(feature_cols)} initial features | categorical passed to LGB: {len(cat_features_lgb)}")

    sup_df, is_train, is_val = prepare_supervised(train_df, cfg, test_df=test_df)
    if cfg.use_blind_validation:
        print("  Validation mode: test-signature blind split")
        test_slots = sorted((test_df["timestamp"].dt.hour * 2 + test_df["timestamp"].dt.minute // 30).astype(np.int16).unique().tolist())
        print(f"  Test slots used in validation: {test_slots[:6]}{'...' if len(test_slots) > 6 else ''}")
        print(f"  Validation window: max(val_days={cfg.val_days}, blind_val_weeks={cfg.blind_val_weeks})")
    print(f"  supervised rows: train={int(is_train.sum()):,} val={int(is_val.sum()):,}")

    hist_maps = build_test_hist_maps(train_df, cfg.target_col) if cfg.use_hist_agg else {
        "global_mean": float(train_df[cfg.target_col].mean()),
        "global_clip_high": float(train_df[cfg.target_col].quantile(cfg.pred_clip_quantile)),
        "route_mean": train_df.groupby("route_id")[cfg.target_col].mean().astype(np.float32),
        "route_hh_mean": pd.Series(dtype=np.float32),
        "route_dow_hh_mean": pd.Series(dtype=np.float32),
        "office_mean": pd.Series(dtype=np.float32),
        "office_hh_mean": pd.Series(dtype=np.float32),
        "office_dow_hh_mean": pd.Series(dtype=np.float32),
        "office_recent_24h": pd.Series(dtype=np.float32),
        "office_recent_7d": pd.Series(dtype=np.float32),
        "route_clip_high": train_df.groupby("route_id")[cfg.target_col].quantile(cfg.pred_clip_quantile).astype(np.float32),
    }

    # Опциональный разминочный проход для отсечения признаков.
    importance_path = dirs["importances"] / f"importance_{run_id}.csv"
    if cfg.use_pruned_features:
        print("\nWarm-up pass for feature pruning...")
        warm_cfg = Config()
        warm_cfg.__dict__.update(cfg.__dict__)
        warm_cfg.use_pruned_features = False
        warm_cfg.use_multi_seed = False
        warm_cfg.seeds = [cfg.seeds[0]]
        warm_result = train_seed_models(cfg.seeds[0], sup_df, feature_cols, base_params, warm_cfg, cat_features_lgb, is_train, is_val)
        warm_imp = aggregate_importance(warm_result.importances)
        warm_imp.to_csv(importance_path, index=False)
        pruned_cols = select_pruned_features(warm_imp, feature_cols, cfg)
        removed = [c for c in feature_cols if c not in pruned_cols]
        print(f"  Pruned features: {len(feature_cols)} -> {len(pruned_cols)} (removed {len(removed)})")
        feature_cols = pruned_cols
    
    print("\nTraining models...")
    train_t0 = time.time()
    seed_results: Dict[int, TrainResult] = {}
    for seed in cfg.seeds:
        print(f"\n  Seed {seed}")
        seed_results[seed] = train_seed_models(seed, sup_df, feature_cols, base_params, cfg, cat_features_lgb, is_train, is_val)

    total_train_time = time.time() - train_t0
    print(f"\nTraining done in {total_train_time:.1f}s")

    for seed, res in seed_results.items():
        if not res.val_preds:
            continue
        seed_raw, _ = summarize_validation(res.val_preds, f"seed_{seed}_raw")
        res.seed_score_raw = seed_raw["score"]
        res.seed_rbias_raw = seed_raw["rbias"]
        seed_step_bias = compute_step_bias(res.val_preds, cfg)
        seed_adj_preds = apply_bias_to_val_preds(res.val_preds, seed_step_bias, cfg.use_step_bias)
        seed_adj_preds = {step: (yt, clip_predictions(yp, None, hist_maps, cfg)) for step, (yt, yp) in seed_adj_preds.items()}
        seed_adj, _ = summarize_validation(seed_adj_preds, f"seed_{seed}_adj")
        res.seed_score_adj = seed_adj["score"]

    seed_weights = compute_seed_weights(seed_results) if cfg.use_weighted_seed_ensemble else {seed: 1.0 / max(len(seed_results), 1) for seed in seed_results}
    print("\nSeed weights:")
    for seed in sorted(seed_weights):
        print(f"  seed={seed} weight={seed_weights[seed]:.4f}")

    # Агрегируем важности по всем итоговым моделям.
    all_importance_frames = [imp for res in seed_results.values() for imp in res.importances]
    importance_df = aggregate_importance(all_importance_frames)
    importance_df.to_csv(importance_path, index=False)

    # Усредняем валидационные предсказания по всем сидам.
    val_preds_raw = combine_seed_val_preds(seed_results, seed_weights)
    overall_raw, val_step_df_raw = summarize_validation(val_preds_raw, "raw")

    step_bias = compute_step_bias(val_preds_raw, cfg)
    print("\nBias ratios:")
    print(f"  global={step_bias.get('global', 1.0):.4f}")
    for step in sorted(k for k in step_bias if isinstance(k, int)):
        print(f"  step={step:2d} ratio={step_bias[step]:.4f}")

    val_preds_adj = apply_bias_to_val_preds(val_preds_raw, step_bias, cfg.use_step_bias)
    val_preds_adj = {step: (yt, clip_predictions(yp, None, hist_maps, cfg)) for step, (yt, yp) in val_preds_adj.items()}

    # Строим исторический бейслайн без утечек данных только по обучающей части.
    train_part = sup_df.loc[is_train]
    hist_maps_train = build_test_hist_maps(train_part, cfg.target_col) if cfg.use_hist_agg else {
        "global_mean": float(train_part[cfg.target_col].mean()),
        "global_clip_high": float(train_part[cfg.target_col].quantile(cfg.pred_clip_quantile)),
        "route_mean": train_part.groupby("route_id")[cfg.target_col].mean().astype(np.float32),
        "route_hh_mean": pd.Series(dtype=np.float32),
        "route_dow_hh_mean": pd.Series(dtype=np.float32),
        "office_mean": pd.Series(dtype=np.float32),
        "office_hh_mean": pd.Series(dtype=np.float32),
        "office_dow_hh_mean": pd.Series(dtype=np.float32),
        "office_recent_24h": pd.Series(dtype=np.float32),
        "office_recent_7d": pd.Series(dtype=np.float32),
        "route_clip_high": train_part.groupby("route_id")[cfg.target_col].quantile(cfg.pred_clip_quantile).astype(np.float32),
    }

    val_indices_ref: Dict[int, np.ndarray] = {}
    for res in seed_results.values():
        if res.val_indices:
            val_indices_ref = res.val_indices
            break

    val_base_preds = build_val_baseline_preds(sup_df, val_indices_ref, val_preds_adj, hist_maps_train)

    holdout_masks: Dict[int, np.ndarray] = {}
    holdout_cutoff: Optional[pd.Timestamp] = None
    calibration_rows = 0
    holdout_rows = 0

    val_model_cal = val_preds_adj
    val_model_hold: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    val_base_cal = val_base_preds
    val_base_hold: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}

    if cfg.use_robust_calibration and val_indices_ref:
        holdout_masks, holdout_cutoff = build_time_holdout_masks(
            val_preds_adj,
            val_indices_ref,
            sup_df,
            cfg.calibration_holdout_frac,
            cfg.calibration_min_rows,
        )
        if holdout_masks:
            val_model_cal = split_val_preds_by_masks(val_preds_adj, holdout_masks, take_holdout=False)
            val_model_hold = split_val_preds_by_masks(val_preds_adj, holdout_masks, take_holdout=True)
            val_base_cal = split_val_preds_by_masks(val_base_preds, holdout_masks, take_holdout=False)
            val_base_hold = split_val_preds_by_masks(val_base_preds, holdout_masks, take_holdout=True)
            calibration_rows = int(sum((~m).sum() for m in holdout_masks.values()))
            holdout_rows = int(sum(m.sum() for m in holdout_masks.values()))
            print("\nRobust calibration split:")
            print(f"  cutoff={holdout_cutoff}")
            print(f"  calibration_rows={calibration_rows:,} holdout_rows={holdout_rows:,}")
        else:
            print("\nRobust calibration split:")
            print("  insufficient rows for time-holdout -> using full validation for calibration")

    y_cal_true, y_cal_pred = flatten_val_preds(val_model_cal)
    if len(y_cal_true) == 0:
        y_cal_true, y_cal_pred = flatten_val_preds(val_preds_adj)
        val_model_cal = val_preds_adj
        val_base_cal = val_base_preds

    blend_weight_model = 1.0
    blend_weight_by_step: Dict[int, float] = {}
    global_k = compute_global_k(y_cal_true, y_cal_pred, cfg)
    baseline_k = global_k
    blend_holdout_fallback = False

    if cfg.use_hist_blend and val_base_cal:
        blend_weight_model, global_k, best_blend_score = optimize_blend_and_k(val_model_cal, val_base_cal, cfg)
        if cfg.use_stepwise_blend:
            step_weights, step_k, step_score = optimize_stepwise_blend_and_k(val_model_cal, val_base_cal, cfg)
            if step_score < best_blend_score:
                blend_weight_by_step = step_weights
                global_k = step_k
                best_blend_score = step_score

        print("\nBlend + K calibration:")
        if blend_weight_by_step:
            print("  stepwise blend is enabled")
            for step in sorted(blend_weight_by_step):
                w_step = blend_weight_by_step[step]
                print(f"  step={step:2d} model_w={w_step:.3f} hist_w={1.0 - w_step:.3f}")
        else:
            print(f"  model_weight={blend_weight_model:.4f}")
            print(f"  hist_weight={1.0 - blend_weight_model:.4f}")
        print(f"  global_K={global_k:.5f}")
        print(f"  calibration_score={best_blend_score:.6f}")

        if val_model_hold:
            hold_baseline = finalize_val_preds(
                val_model_hold,
                {},
                1.0,
                {},
                baseline_k,
                hist_maps,
                cfg,
                use_hist_blend=False,
            )
            hold_candidate = finalize_val_preds(
                val_model_hold,
                val_base_hold,
                blend_weight_model,
                blend_weight_by_step,
                global_k,
                hist_maps,
                cfg,
                use_hist_blend=True,
            )
            yhb_t, yhb_p = flatten_val_preds(hold_baseline)
            yhc_t, yhc_p = flatten_val_preds(hold_candidate)
            if len(yhb_t) and len(yhc_t):
                hold_base_score = compute_metrics(yhb_t, yhb_p)["score"]
                hold_cand_score = compute_metrics(yhc_t, yhc_p)["score"]
                print(f"  holdout_baseline_score={hold_base_score:.6f}")
                print(f"  holdout_candidate_score={hold_cand_score:.6f}")
                if hold_cand_score > hold_base_score + cfg.robust_tolerance:
                    blend_holdout_fallback = True
                    blend_weight_model = 1.0
                    blend_weight_by_step = {}
                    global_k = baseline_k
                    print("  holdout guard: fallback to model-only calibration")
    else:
        print("\nBlend + K calibration:")
        print("  historical blend is disabled or unavailable")
        print(f"  global_K={global_k:.5f}")

    val_preds_final = finalize_val_preds(
        val_preds_adj,
        val_base_preds,
        blend_weight_model,
        blend_weight_by_step,
        global_k,
        hist_maps,
        cfg,
        use_hist_blend=bool(cfg.use_hist_blend and val_base_preds),
    )

    step_k_map: Dict[int, float] = {}
    step_k_holdout_disabled = False
    if cfg.use_step_k_calibration:
        val_preds_final_cal = finalize_val_preds(
            val_model_cal,
            val_base_cal,
            blend_weight_model,
            blend_weight_by_step,
            global_k,
            hist_maps,
            cfg,
            use_hist_blend=bool(cfg.use_hist_blend and val_base_cal),
        )
        step_k_try = compute_step_k_map(val_preds_final_cal, cfg)
        keep_step_k = True

        if val_model_hold:
            val_preds_final_hold = finalize_val_preds(
                val_model_hold,
                val_base_hold,
                blend_weight_model,
                blend_weight_by_step,
                global_k,
                hist_maps,
                cfg,
                use_hist_blend=bool(cfg.use_hist_blend and val_base_hold),
            )
            hold_before = val_preds_final_hold
            hold_after = apply_step_k_to_preds(val_preds_final_hold, step_k_try)
            yh0_t, yh0_p = flatten_val_preds(hold_before)
            yh1_t, yh1_p = flatten_val_preds(hold_after)
            if len(yh0_t) and len(yh1_t):
                hold_before_score = compute_metrics(yh0_t, yh0_p)["score"]
                hold_after_score = compute_metrics(yh1_t, yh1_p)["score"]
                print("\nStep K holdout check:")
                print(f"  before={hold_before_score:.6f}")
                print(f"  after={hold_after_score:.6f}")
                if hold_after_score > hold_before_score + cfg.robust_tolerance:
                    keep_step_k = False
                    step_k_holdout_disabled = True
                    print("  holdout guard: disabling step-wise K calibration")

        if keep_step_k:
            step_k_map = step_k_try
            print("\nStep K calibration:")
            for step in sorted(step_k_map):
                print(f"  step={step:2d} K={step_k_map[step]:.4f}")
            val_preds_final = apply_step_k_to_preds(val_preds_final, step_k_map)

    smoothing_holdout_disabled = False
    if cfg.use_recursive_smoothing and val_indices_ref:
        print("\nRecursive smoothing:")
        print(f"  start_step={cfg.recursive_start_step} direct_weight={cfg.recursive_direct_weight:.3f}")
        val_preds_smoothed = apply_recursive_smoothing_to_val_preds(val_preds_final, val_indices_ref, sup_df, cfg)
        if holdout_masks:
            hold_before = split_val_preds_by_masks(val_preds_final, holdout_masks, take_holdout=True)
            hold_after = split_val_preds_by_masks(val_preds_smoothed, holdout_masks, take_holdout=True)
            yhs0_t, yhs0_p = flatten_val_preds(hold_before)
            yhs1_t, yhs1_p = flatten_val_preds(hold_after)
            if len(yhs0_t) and len(yhs1_t):
                score_before = compute_metrics(yhs0_t, yhs0_p)["score"]
                score_after = compute_metrics(yhs1_t, yhs1_p)["score"]
                print(f"  holdout_before={score_before:.6f}")
                print(f"  holdout_after={score_after:.6f}")
                if score_after > score_before + cfg.robust_tolerance:
                    smoothing_holdout_disabled = True
                    print("  holdout guard: disabling recursive smoothing")
                else:
                    val_preds_final = val_preds_smoothed
            else:
                val_preds_final = val_preds_smoothed
        else:
            val_preds_final = val_preds_smoothed

    use_rounded_output = False
    if cfg.submission_rounding and val_preds_final:
        y_true_all, y_pred_all = flatten_val_preds(val_preds_final)
        raw_score = compute_metrics(y_true_all, y_pred_all)["score"]
        rnd_score = compute_metrics(y_true_all, np.maximum(np.round(y_pred_all), 0.0))["score"]

        basis_name = "full_val"
        basis_raw = raw_score
        basis_rnd = rnd_score
        if cfg.auto_round_by_val and holdout_masks:
            val_hold = split_val_preds_by_masks(val_preds_final, holdout_masks, take_holdout=True)
            yh_t, yh_p = flatten_val_preds(val_hold)
            if len(yh_t):
                basis_name = "holdout"
                basis_raw = compute_metrics(yh_t, yh_p)["score"]
                basis_rnd = compute_metrics(yh_t, np.maximum(np.round(yh_p), 0.0))["score"]

        if cfg.auto_round_by_val:
            tol = cfg.robust_tolerance if basis_name == "holdout" else 0.0
            use_rounded_output = bool(basis_rnd <= basis_raw + tol)
        else:
            use_rounded_output = True

        print("\nRounding check:")
        print(f"  full_raw_score={raw_score:.6f}")
        print(f"  full_rounded_score={rnd_score:.6f}")
        print(f"  selection_basis={basis_name}")
        print(f"  basis_raw_score={basis_raw:.6f}")
        print(f"  basis_rounded_score={basis_rnd:.6f}")
        print(f"  use_rounded_output={int(use_rounded_output)}")

        if use_rounded_output:
            val_preds_final = {
                step: (yt, np.maximum(np.round(yp), 0.0))
                for step, (yt, yp) in val_preds_final.items()
            }

    overall_adj, val_step_df_adj = summarize_validation(val_preds_final, "final_blend_k")

    print("\nGenerating test predictions...")
    pred_t0 = time.time()
    submission = predict_test(
        train_df,
        test_df,
        feature_cols,
        seed_results,
        seed_weights,
        step_bias,
        blend_weight_model,
        blend_weight_by_step,
        global_k,
        step_k_map,
        cfg,
        hist_maps,
    )
    pred_time = time.time() - pred_t0
    submission_path = dirs["submissions"] / f"submission_{run_id}.csv"
    submission = submission[["id", "y_pred"]]
    if use_rounded_output:
        submission["y_pred"] = np.maximum(np.round(submission["y_pred"].to_numpy()), 0.0).astype(np.int64)
    else:
        submission["y_pred"] = np.maximum(submission["y_pred"].to_numpy(), 0.0)
    submission.to_csv(submission_path, index=False)
    print(f"  Saved submission: {submission_path}")
    print(submission.head())

    # Сохраняем OOF / детали валидации.
    oof_rows = []
    for step, (yt, yp) in val_preds_final.items():
        oof_rows.append(pd.DataFrame({"step": step, "y_true": yt, "y_pred": yp}))
    oof_path = dirs["oof"] / f"oof_{run_id}.csv"
    pd.concat(oof_rows, ignore_index=True).to_csv(oof_path, index=False)

    step_metrics_path = dirs["experiments"] / f"step_metrics_{run_id}.csv"
    step_metrics = val_step_df_raw.merge(val_step_df_adj, on="step", suffixes=("_raw", "_adj"))
    step_metrics.to_csv(step_metrics_path, index=False)

    result_record = {
        "run_id": run_id,
        "backend": backend_name,
        "score_raw": overall_raw["score"],
        "score_adj": overall_adj["score"],
        "wape_adj": overall_adj["wape"],
        "rbias_adj": overall_adj["rbias"],
        "train_days": cfg.train_days,
        "forecast_points": cfg.forecast_points,
        "n_rounds": cfg.n_rounds,
        "early_stop": cfg.early_stop,
        "n_folds": cfg.n_folds,
        "use_step_bias": int(cfg.use_step_bias),
        "use_status_features": int(cfg.use_status_features),
        "use_blind_validation": int(cfg.use_blind_validation),
        "use_strict_time_split": int(cfg.use_strict_time_split),
        "use_weekly_fourier": int(cfg.use_weekly_fourier),
        "use_step_lag_alignment": int(cfg.use_step_lag_alignment),
        "use_office_roll_agg": int(cfg.use_office_roll_agg),
        "blind_val_weeks": cfg.blind_val_weeks,
        "use_multi_seed": int(cfg.use_multi_seed),
        "use_step_specific_params": int(cfg.use_step_specific_params),
        "use_hist_agg": int(cfg.use_hist_agg),
        "use_hist_blend": int(cfg.use_hist_blend),
        "use_stepwise_blend": int(cfg.use_stepwise_blend),
        "use_robust_calibration": int(cfg.use_robust_calibration),
        "calibration_holdout_frac": cfg.calibration_holdout_frac,
        "calibration_min_rows": cfg.calibration_min_rows,
        "robust_tolerance": cfg.robust_tolerance,
        "calibration_rows": int(calibration_rows),
        "holdout_rows": int(holdout_rows),
        "holdout_cutoff": str(holdout_cutoff) if holdout_cutoff is not None else "",
        "blend_holdout_fallback": int(blend_holdout_fallback),
        "blend_weight_model": float(blend_weight_model),
        "blend_weight_by_step": "|".join([f"{s}:{blend_weight_by_step[s]:.3f}" for s in sorted(blend_weight_by_step)]) if blend_weight_by_step else "",
        "global_k": float(global_k),
        "use_step_k_calibration": int(cfg.use_step_k_calibration),
        "step_k_holdout_disabled": int(step_k_holdout_disabled),
        "step_k_map": "|".join([f"{s}:{step_k_map[s]:.4f}" for s in sorted(step_k_map)]) if step_k_map else "",
        "use_recursive_smoothing": int(cfg.use_recursive_smoothing),
        "smoothing_holdout_disabled": int(smoothing_holdout_disabled),
        "recursive_start_step": cfg.recursive_start_step,
        "recursive_direct_weight": cfg.recursive_direct_weight,
        "use_rounded_output": int(use_rounded_output),
        "use_office_agg": int(cfg.use_office_agg),
        "use_pruned_features": int(cfg.use_pruned_features),
        "use_score_eval": int(cfg.use_score_eval),
        "use_custom_wape_objective": int(cfg.use_custom_wape_objective),
        "wape_smooth_eps": cfg.wape_smooth_eps,
        "use_weighted_seed_ensemble": int(cfg.use_weighted_seed_ensemble),
        "use_clipping": int(cfg.use_clipping),
        "gpu_platform_id": cfg.gpu_platform_id,
        "gpu_device_id": cfg.gpu_device_id,
        "seeds": ",".join(map(str, cfg.seeds)),
        "n_features": len(feature_cols),
        "train_time_sec": round(total_train_time, 3),
        "pred_time_sec": round(pred_time, 3),
        "submission_path": str(submission_path),
        "importance_path": str(importance_path),
        "oof_path": str(oof_path),
    }
    results_csv = dirs["experiments"] / "results.csv"
    save_experiment_result(results_csv, result_record)

    # Дополнительно сохраняем конфиг + коэффициенты смещения для воспроизводимости.
    summary_path = dirs["experiments"] / f"summary_{run_id}.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "config": {k: (str(v) if isinstance(v, Path) else v) for k, v in asdict(cfg).items()},
                "backend": backend_name,
                "step_bias": {str(k): float(v) for k, v in step_bias.items()},
                "result": result_record,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    print("\nArtifacts:")
    print(f"  results:    {results_csv}")
    print(f"  summary:    {summary_path}")
    print(f"  step metric:{step_metrics_path}")
    print(f"  importance: {importance_path}")
    print(f"  oof:        {oof_path}")
    print(f"  submission: {submission_path}")
    print(f"\nTotal time: {time.time() - script_t0:.1f}s")


if __name__ == "__main__":
    main()
