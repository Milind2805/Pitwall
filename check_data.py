import pandas as pd, json, glob, os
for d in sorted(glob.glob("data/20*_*")):
    try:
        t0 = pd.Timestamp(json.load(open(f"{d}/session.json"))["date_start"])
        laps = pd.read_csv(f"{d}/laps.csv").dropna(subset=["lap_duration", "date_start"])
        end = ((pd.to_datetime(laps.date_start, utc=True, format="ISO8601") - t0).dt.total_seconds() + laps.lap_duration).max()
        iv = pd.read_csv(f"{d}/intervals.csv").t.max()
        flag = "  <-- TRUNCATED" if iv < end - 60 else ""
        print(f"{os.path.basename(d):22} race end {end:7.0f}  intervals end {iv:7.0f}{flag}")
    except Exception as ex:
        print(os.path.basename(d), "error:", ex)