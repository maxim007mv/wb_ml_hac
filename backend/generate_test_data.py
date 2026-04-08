#!/usr/bin/env python3
"""
Генерирует маленький синтетический датасет (5 маршрутов, ~3 недели)
для быстрой проверки всего пайплайна: обучение → сервер → API.

Запуск:
    cd backend
    python3 generate_test_data.py
"""
import numpy as np
import pandas as pd
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent / "data"
N_ROUTES = 5
DAYS_TRAIN = 21          # 3 недели
SLOTS_PER_DAY = 48       # 30-мин интервалы
TEST_SLOTS = 10           # 10 шагов на маршрут в test

def main():
    DATA_DIR.mkdir(exist_ok=True)
    rng = np.random.default_rng(42)

    # Маршруты и офисы — берём "реалистичные" int ID
    route_ids = [29, 65, 191, 222, 558]
    office_map = {29: 4, 65: 7, 191: 4, 222: 12, 558: 7}

    train_start = pd.Timestamp("2025-04-01 00:00:00")
    n_train_slots = DAYS_TRAIN * SLOTS_PER_DAY  # 1008

    rows = []
    for rid in route_ids:
        oid = office_map[rid]
        for slot_i in range(n_train_slots):
            ts = train_start + pd.Timedelta(minutes=30 * slot_i)
            hour = ts.hour
            dow = ts.dayofweek

            # Синтетический target: сезонность по часу + день недели + шум
            base = 20 + 15 * np.sin(2 * np.pi * hour / 24) + 5 * (dow < 5)
            target = max(0, base + rng.normal(0, 4))

            # Синтетические status_ колонки
            statuses = rng.integers(0, 5000, size=8)

            rows.append({
                "office_from_id": oid,
                "route_id": rid,
                "timestamp": ts,
                **{f"status_{i+1}": int(statuses[i]) for i in range(8)},
                "target_2h": round(target, 1),
            })

    train_df = pd.DataFrame(rows)
    train_df = train_df.sort_values(["route_id", "timestamp"]).reset_index(drop=True)

    # Test: 10 слотов на маршрут, начинаются сразу после train
    test_start = train_start + pd.Timedelta(minutes=30 * n_train_slots)
    test_rows = []
    idx = 0
    for rid in route_ids:
        for step_i in range(TEST_SLOTS):
            ts = test_start + pd.Timedelta(minutes=30 * step_i)
            test_rows.append({"id": idx, "route_id": rid, "timestamp": ts})
            idx += 1

    test_df = pd.DataFrame(test_rows)

    # Сохраняем — перезаписываем (для тестов это ОК)
    # Но сначала спрячем оригинальные файлы, если они большие
    train_path = DATA_DIR / "train_team_track.parquet"
    test_path = DATA_DIR / "test_team_track.parquet"

    # Бекап оригиналов
    orig_train = DATA_DIR / "train_team_track_ORIG.parquet"
    orig_test = DATA_DIR / "test_team_track_ORIG.parquet"
    if train_path.exists() and not orig_train.exists():
        train_path.rename(orig_train)
        print(f"  Оригинал сохранён: {orig_train.name}")
    if test_path.exists() and not orig_test.exists():
        test_path.rename(orig_test)
        print(f"  Оригинал сохранён: {orig_test.name}")

    train_df.to_parquet(train_path, index=False)
    test_df.to_parquet(test_path, index=False)

    print(f"✅ Синтетические данные сгенерированы:")
    print(f"   Train: {train_df.shape} -> {train_path}")
    print(f"   Test:  {test_df.shape}  -> {test_path}")
    print(f"   Маршруты: {route_ids}")
    print(f"   Период train: {train_df['timestamp'].min()} -> {train_df['timestamp'].max()}")
    print(f"   Период test:  {test_df['timestamp'].min()} -> {test_df['timestamp'].max()}")
    print(f"\n   Дальше: python3 train_models.py && python3 test_pipeline.py")


if __name__ == "__main__":
    main()
