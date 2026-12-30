import math, time
import pandas as pd
import requests
import config as C

def dem():
    s, w, n, e = C.BBOX
    for lat in range(math.floor(s), math.floor(n) + 1):
        for lon in range(math.floor(w), math.floor(e) + 1):
            name = f"Copernicus_DSM_COG_10_N{lat:02d}_00_E{lon:03d}_00_DEM"
            f = C.RAW / f"{name}.tif"
            if f.exists():
                print("have", f.name); continue
            url = f"https://copernicus-dem-30m.s3.amazonaws.com/{name}/{name}.tif"
            print("downloading", url)
            tmp = f.with_suffix(".part")
            with requests.get(url, stream=True, timeout=300) as r:
                r.raise_for_status()
                with open(tmp, "wb") as fh:
                    for chunk in r.iter_content(1 << 20):
                        fh.write(chunk)
            tmp.rename(f)

def rain():
    out = C.RAW / "rain_hourly.csv"
    if out.exists():
        print("have", out.name); return
    parts = []
    start, end = pd.Timestamp(C.RAIN_START), pd.Timestamp(C.RAIN_END)
    while start <= end:
        stop = min(start + pd.DateOffset(years=5) - pd.Timedelta(days=1), end)
        params = dict(latitude=C.RAIN_LAT, longitude=C.RAIN_LON, start_date=f"{start:%Y-%m-%d}",
                      end_date=f"{stop:%Y-%m-%d}", hourly="precipitation",
                      models="era5", timezone="Asia/Colombo")
        for attempt in range(5):
            r = requests.get("https://archive-api.open-meteo.com/v1/archive", params=params, timeout=300)
            if r.status_code != 429:
                break
            print("rate limited, waiting 70 s"); time.sleep(70)
        r.raise_for_status()
        h = r.json()["hourly"]
        parts.append(pd.DataFrame({"time": h["time"], "precip_mm": h["precipitation"]}))
        print(f"rain {start:%Y}-{stop:%Y} ok")
        start = stop + pd.Timedelta(days=1)
        time.sleep(3)
    pd.concat(parts).to_csv(out, index=False)

if __name__ == "__main__":
    dem(); rain()
