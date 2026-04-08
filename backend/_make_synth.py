#!/usr/bin/env python3
"""Generate small synthetic datasets for fast e2e testing."""
import numpy as np
import pandas as pd
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent / "data"
np.random.seed(42)

n_routes = 5
n_offices = 2
n_days = 30
steps_per_day = 48

rows = []
for r in range(n_routes):
    base_ts = pd.Timestamp("2026-03-01")
    for t in range(n_days * steps_per_day):
        ts = base_ts + pd.Timedelta(minutes=30 * t)
        hour = ts.hour
        target = max(0, 20 + 15 * np.sin(2 * np.pi * hour / 24 - np.pi / 2) + np.random.normal(0, 3))
        row = {
            "route_id": f"route_{r}",
            "office_from_id": f"office_{r % n_offices}",
            "timestamp": ts,
            "target_2h": round(target, 1),
        }
        for s in range(1, 6):
            row[f"status_{s}"] = 0
        rows.append(row)

train_df = pd.DataFrame(rows)

test_start = pd.Timestamp("2026-03-01") + pd.Timedelta(days=n_days)
test_rows = []
for r in range(n_routes):
    for t in range(steps_per_day * 2):
        ts = test_start + pd.Timedelta(minutes=30 * t)
        test_rows.append({
            "id": r * steps_per_day * 2 + t,
            "route_id": f"route_{r}",
            "office_from_id": f"office_{r % n_offices}",
            "timestamp": ts,
        })

test_df = pd.DataFrame(test_rows)

train_df.to_parquet(DATA_DIR / "train_team_track.parquet", index=False)
test_df.to_parquet(DATA_DIR / "test_team_track.parquet", index=False)
print(f"Train: {train_df.shape}")
print(f"Test:  {test_df.shape}")
print("Done")
