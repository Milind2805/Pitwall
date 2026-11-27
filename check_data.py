import pandas as pd, json
d = "data/2024_Interlagos"          # adjust to your folder name
t0 = pd.Timestamp(json.load(open(f"{d}/session.json"))["date_start"])
laps = pd.read_csv(f"{d}/laps.csv").dropna(subset=["lap_duration", "date_start"])
laps["t"] = (pd.to_datetime(laps.date_start, utc=True, format="ISO8601") - t0).dt.total_seconds() + laps.lap_duration

print("laps.csv      max t:", round(laps.t.max()), "| lap 49 ends:", round(laps.t[laps.lap_number == 49].min()))
for f in ("telemetry.csv.gz", "positions.csv", "intervals.csv"):
    t = pd.read_csv(f"{d}/{f}").t
    print(f"{f:17} max t:", round(t.max()), "| rows:", len(t))
print(json.load(open(f"{d}/session.json")))