#!/usr/bin/env python3
"""
Скрипт обучения моделей LightGBM для SDS Dashboard.

Использует ВЕСЬ код из solution_wape_fourier (1).py через ml_engine:
  - ml.Config, ml.label_encode_ids, ml.add_features
  - ml.build_feature_cols, ml.prepare_supervised
  - ml.get_base_lgb_params, ml.get_step_params
  - ml.apply_step_time_alignment, ml.apply_step_lag_alignment
  - ml.build_test_hist_maps, ml.compute_metrics

Обучает DASHBOARD_FORECAST_STEPS моделей (по одной на каждый шаг прогноза)
и сохраняет артефакты в backend/models/.

Запуск:
    cd backend
    python3 train_models.py
"""
import json
import pickle
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

# ml_engine реэкспортирует ВСЕ функции из solution_wape_fourier
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ml_engine import (
    Config,
    label_encode_ids,
    add_features,
    build_feature_cols,
    prepare_supervised,
    get_base_lgb_params,
    get_step_params,
    apply_step_time_alignment,
    apply_step_lag_alignment,
    build_test_hist_maps,
    compute_metrics,
    DASHBOARD_FORECAST_STEPS,
)

_BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = _BASE_DIR / "models"
DATA_DIR = _BASE_DIR / "data"
N_ROUNDS = 300
EARLY_STOP = 50
SEED = 42


def main():
    t_start = time.time()
    MODELS_DIR.mkdir(exist_ok=True)

    # ─── 1. Загрузка данных ───────────────────────────────
    print(f"[1/6] Загрузка данных из {DATA_DIR}...")
    train_df_raw = pd.read_parquet(DATA_DIR / "train_team_track.parquet")
    test_df = pd.read_parquet(DATA_DIR / "test_team_track.parquet")
    print(f"  train: {train_df_raw.shape}  test: {test_df.shape}")

    # ─── 2. Label encoding (из solution) ──────────────────
    print("[2/6] Label encoding (solution.label_encode_ids)...")
    label_encode_ids(train_df_raw, test_df, ["route_id", "office_from_id"])

    # Сортировка (как в solution main())
    train_df_raw = train_df_raw.sort_values(["route_id", "timestamp"]).reset_index(drop=True)
    test_df = test_df.sort_values(["route_id", "timestamp"]).reset_index(drop=True)

    # ─── 3. Feature engineering (из solution) ─────────────
    print("[3/6] Генерация фичей (solution.add_features)...")
    t0 = time.time()

    cfg = Config()
    cfg.forecast_points = DASHBOARD_FORECAST_STEPS
    cfg.use_status_features = False
    cfg.use_gpu = False

    train_df = add_features(train_df_raw, cfg, [])
    print(f"  Фичи построены за {time.time() - t0:.1f} сек")

    feature_cols = build_feature_cols(train_df, cfg)
    print(f"  Итого фичей: {len(feature_cols)}")

    # ─── 4. Supervised матрица (из solution) ──────────────
    print("[4/6] Подготовка обучающей матрицы (solution.prepare_supervised)...")
    sup_df, is_train, is_val = prepare_supervised(train_df, cfg, test_df=test_df)
    print(f"  train rows: {int(is_train.sum()):,}  val rows: {int(is_val.sum()):,}")

    # Hist maps (из solution)
    hist_maps = build_test_hist_maps(train_df, cfg.target_col)

    # ─── 5. Обучение моделей ─────────────────────────────
    print(f"[5/6] Обучение {DASHBOARD_FORECAST_STEPS} моделей...")
    print(f"  seed={SEED}, rounds={N_ROUNDS}, early_stop={EARLY_STOP}")

    # Параметры (из solution)
    base_params = get_base_lgb_params(cfg)
    base_params.update({
        "device": "cpu",
        "seed": SEED,
        "verbose": -1,
    })

    cat_features = [c for c in ["route_id", "office_from_id"] if c in feature_cols]

    for step in range(1, DASHBOARD_FORECAST_STEPS + 1):
        target_col = f"target_step_{step}"
        if target_col not in sup_df.columns:
            print(f"  [!] Колонка {target_col} не найдена, пропуск шага {step}")
            continue

        print(f"\n  --- Шаг {step}/{DASHBOARD_FORECAST_STEPS} ({step * 30} мин) ---")

        # Step-specific params (из solution)
        step_params = get_step_params(step, base_params, cfg)
        step_params["seed"] = SEED

        Xtr = sup_df.loc[is_train, feature_cols].copy()
        ytr = sup_df.loc[is_train, target_col]
        Xvl = sup_df.loc[is_val, feature_cols].copy()
        yvl = sup_df.loc[is_val, target_col]

        # Time alignment (из solution)
        Xtr = apply_step_time_alignment(Xtr, sup_df.loc[is_train, "timestamp"], step)
        Xvl = apply_step_time_alignment(Xvl, sup_df.loc[is_val, "timestamp"], step)

        # Lag alignment (из solution)
        if cfg.use_step_lag_alignment:
            Xtr = apply_step_lag_alignment(Xtr, step)
            Xvl = apply_step_lag_alignment(Xvl, step)

        # Фильтр NaN
        ok_tr = ytr.notna()
        ok_vl = yvl.notna()

        ds_tr = lgb.Dataset(Xtr.loc[ok_tr], ytr.loc[ok_tr], categorical_feature=cat_features)
        ds_vl = lgb.Dataset(Xvl.loc[ok_vl], yvl.loc[ok_vl], categorical_feature=cat_features, reference=ds_tr)

        t0 = time.time()
        booster = lgb.train(
            step_params,
            ds_tr,
            num_boost_round=N_ROUNDS,
            valid_sets=[ds_vl],
            callbacks=[
                lgb.early_stopping(EARLY_STOP, first_metric_only=True, verbose=False),
                lgb.log_evaluation(period=0),
            ],
        )
        elapsed = time.time() - t0

        # Метрики на валидации (из solution)
        pred_val = np.maximum(booster.predict(Xvl.loc[ok_vl]), 0.0)
        metrics = compute_metrics(yvl.loc[ok_vl].to_numpy(), pred_val)
        mae = np.mean(np.abs(yvl.loc[ok_vl].to_numpy() - pred_val))

        model_path = MODELS_DIR / f"model_step_{step}.txt"
        booster.save_model(str(model_path))
        print(f"  Сохранено: {model_path.name}")
        print(f"  Время: {elapsed:.1f}s | WAPE: {metrics['wape']:.4f} | "
              f"|RBias|: {metrics['rbias']:.5f} | MAE: {mae:.2f} | "
              f"Score: {metrics['score']:.4f}")

    # ─── 6. Сохранение артефактов ─────────────────────────
    print("\n[6/6] Сохранение артефактов...")

    with open(MODELS_DIR / "feature_cols.json", "w") as f:
        json.dump(feature_cols, f)
    print(f"  feature_cols.json ({len(feature_cols)} признаков)")

    with open(MODELS_DIR / "hist_maps.pkl", "wb") as f:
        pickle.dump(hist_maps, f)
    print(f"  hist_maps.pkl ({len(hist_maps)} ключей)")

    if "office_from_id" in train_df.columns:
        route_office = train_df.drop_duplicates("route_id").set_index("route_id")["office_from_id"]
    else:
        route_office = pd.Series(dtype=np.int32)

    with open(MODELS_DIR / "route_office.pkl", "wb") as f:
        pickle.dump(route_office, f)
    print(f"  route_office.pkl ({len(route_office)} маршрутов)")

    total = time.time() - t_start
    print(f"\nОбучение завершено за {total:.0f} сек")
    print(f"Модели: {MODELS_DIR.resolve()}")
    print("Для запуска сервера: python3 server.py")


if __name__ == "__main__":
    main()
