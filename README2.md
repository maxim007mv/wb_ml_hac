# README2 — Описание улучшений и технических деталей интеграции

## Ключевое изменение: полная интеграция ML-ядра

Бэкенд (`backend/ml_engine.py`) теперь **напрямую импортирует и использует весь код** из оригинального solution-скрипта `solution_wape_fourier (1).py` (2 157 строк) через `importlib`. Ранее бэкенд содержал упрощённую реимплементацию отдельных функций — теперь это тонкий wrapper над полным ML-кодом. Ни одна функция не переписана вручную: все вычисления выполняются оригинальным скриптом.

---

## Что было сделано

### 1. Импорт полного ML-скрипта через `importlib`

`ml_engine.py` загружает `solution_wape_fourier (1).py` как Python-модуль и реэкспортирует **все 50+ публичных функций и классов**:

```python
_spec = importlib.util.spec_from_file_location("solution_wape_fourier", str(_SCRIPT_PATH))
ml = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ml)
```

Любой модуль бэкенда (`train_models.py`, `api.py`) может импортировать любую функцию solution через `from ml_engine import ...`.

### 2. Исправлен `label_encode_ids`

Корневая причина пустых графиков: бэкенд **не вызывал** `label_encode_ids` из solution-скрипта при загрузке данных. Без этого шага `route_id` оставались строковыми, все lookup-ы в `hist_maps`, моделях и `route_office` возвращали пустоту.

Теперь `MLEngine.load_data_and_models()` вызывает `ml.label_encode_ids(train_df, test_df, ["route_id", "office_from_id"])` — точно как в `main()` оригинала.

### 3. Полный feature engineering из solution

При обучении и инференсе используются **все функции** генерации признаков:

| Функция | Назначение |
|---|---|
| `add_time_features` | ~30 фурье-гармоник, `half_hour`, `dayofweek`, `is_weekend` |
| `add_features` | Лаги до `tlag_1008` (21 день), скользящие агрегаты, `hist_agg`, `office_roll_agg`, `status_*` |
| `build_feature_cols` | Финальный отбор колонок-признаков |
| `prepare_supervised` | Создание target-шагов `target_step_1..4`, train/val split |
| `build_test_hist_maps` | Исторические средние route×dow×halfhour, office×dow×halfhour и т.д. |
| `apply_step_time_alignment` | Коррекция временных признаков по номеру шага |
| `apply_step_lag_alignment` | Коррекция лагов (сдвиг `tlag_*` на `step-1`) |
| `build_step_test_matrix` | Построение матрицы признаков для инференса |
| `build_hist_baseline` | Бейзлайн: 85% route + 15% office |
| `clip_predictions` | Обрезка выбросов на основе исторических максимумов |
| `get_step_params` | Параметры LightGBM, специфичные для каждого шага |
| `compute_metrics` | WAPE + RBias (метрика соревнования) |

### 4. Переписан `train_models.py`

Скрипт обучения полностью использует функции из solution через реэкспорт `ml_engine`:

- `Config` — параметры из solution
- `get_base_lgb_params` / `get_step_params` — параметры LightGBM для каждого шага
- `prepare_supervised` — корректное создание таргет-столбцов
- `apply_step_time_alignment` / `apply_step_lag_alignment` — пошаговые коррекции
- `compute_metrics` — метрика WAPE+RBias на валидации

### 5. Артефакты инференса

Обучение сохраняет 7 файлов в `backend/models/`:

| Файл | Описание |
|---|---|
| `model_step_1.txt` ... `model_step_4.txt` | Веса LightGBM для каждого из 4 шагов (30/60/90/120 мин) |
| `feature_cols.json` | Список признаков (98+ фичей) |
| `hist_maps.pkl` | Исторические агрегаты для бейзлайна и клипирования |
| `route_office.pkl` | Маппинг route_id → office_from_id |

### 6. MLEngine — тонкий wrapper

Класс `MLEngine` (~250 строк) не содержит собственной ML-логики. Он:

1. Загружает данные и вызывает `ml.label_encode_ids`
2. Загружает сохранённые модели и артефакты
3. Строит `last_rows` через `ml.add_features` (для `build_step_test_matrix`)
4. Для каждого запроса вызывает `ml.build_step_test_matrix` → `ml.apply_step_lag_alignment` → `lgb.predict` → `ml.clip_predictions`
5. Строит бейзлайн через `ml.build_hist_baseline`

---

## Архитектура данных

```
solution_wape_fourier (1).py    ← SSoT: 2157 строк ML-кода
        │
        │  importlib
        ▼
backend/ml_engine.py            ← wrapper + MLEngine class
        │
    ┌───┴───┐
    ▼       ▼
train_models.py   api.py (FastAPI)
    │               │
    ▼               ▼
backend/models/   HTTP JSON → sds-dashboard (React)
```

---

## Как запустить

### Обучение моделей
```bash
cd backend
pip install -r requirements.txt
python3 train_models.py
```

### Сервер инференса
```bash
python3 server.py
# → http://localhost:8000
```

### Фронтенд
```bash
cd sds-dashboard
npm install
npm run dev
# → http://localhost:5173
```

---

## Используемые функции из solution (полный список)

Все 50+ функций и классов из `solution_wape_fourier (1).py` доступны через `ml_engine`:

`Config`, `TrainResult`, `env_bool`, `env_int`, `env_float`, `env_int_list`, `label_encode_ids`, `add_time_features`, `add_features`, `add_group_history_mean`, `build_feature_cols`, `build_test_hist_maps`, `build_hist_baseline`, `build_step_test_matrix`, `apply_step_time_alignment`, `apply_step_lag_alignment`, `prepare_supervised`, `get_base_lgb_params`, `get_step_params`, `get_device_params`, `compute_metrics`, `safe_ratio`, `clip_predictions`, `make_dataset`, `train_one_fold`, `train_seed_models`, `compute_step_bias`, `aggregate_importance`, `select_pruned_features`, `flatten_val_preds`, `finalize_val_preds`, `compute_seed_weights`, `combine_seed_val_preds`, `summarize_validation`, `apply_bias_to_val_preds`, `compute_global_k`, `compute_step_k_map`, `apply_step_k_to_preds`, `apply_recursive_smoothing_to_val_preds`, `build_val_baseline_preds`, `optimize_blend_and_k`, `optimize_stepwise_blend_and_k`, `apply_stepwise_blend`, `predict_test`, `build_time_holdout_masks`, `split_val_preds_by_masks`, `map_series_with_fallback`, `make_smoothed_wape_objective`, `competition_feval`, `time_splits`, `ensure_dirs`, `timestamp_run_id`, `save_experiment_result`, `aggregate_records`, `try_train_backend`, `build_feature_cache_path`, `make_submission_ensemble`.
