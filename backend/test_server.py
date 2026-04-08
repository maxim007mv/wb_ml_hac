#!/usr/bin/env python3
"""Quick server test — starts server, makes requests, checks results."""
import subprocess, sys, time, json, signal, urllib.request
from pathlib import Path

BASE = Path(__file__).resolve().parent

proc = subprocess.Popen(
    [sys.executable, "-m", "uvicorn", "api:app", "--host", "127.0.0.1", "--port", "8099", "--no-access-log"],
    cwd=str(BASE),
    stdout=subprocess.PIPE, stderr=subprocess.PIPE
)

try:
    time.sleep(8)
    if proc.poll() is not None:
        print("Server DIED! rc:", proc.returncode)
        print("STDOUT:", proc.stdout.read().decode()[:1500])
        print("STDERR:", proc.stderr.read().decode()[:1500])
        sys.exit(1)

    print("Server is running, testing...")

    resp = urllib.request.urlopen("http://127.0.0.1:8099/api/routes", timeout=5)
    routes = json.loads(resp.read())
    print(f"Routes: {routes}")

    route = routes[0]
    resp2 = urllib.request.urlopen(f"http://127.0.0.1:8099/api/forecast?route_id={route}", timeout=15)
    data = json.loads(resp2.read())
    tl = data["chart_data"]["timeline"]
    fc = [p["forecast"] for p in tl if p["forecast"] is not None]
    bl = [p["baseline"] for p in tl if p.get("baseline") and p["baseline"] > 0]
    fa = [p["fact"] for p in tl if p["fact"] is not None]
    print(f"Timeline: {len(tl)} pts | Facts: {len(fa)} | Forecasts: {fc} | Baselines(>0): {len(bl)}")
    print(f"Summary: {data['summary']}")
    print(f"Alerts: {len(data.get('alerts', []))}")

    assert len(fc) > 0 and any(v > 0 for v in fc), "Forecasts are empty or all zeros!"
    print("\n✅ API WORKS CORRECTLY")

finally:
    proc.send_signal(signal.SIGTERM)
    try:
        proc.wait(timeout=5)
    except Exception:
        proc.kill()
