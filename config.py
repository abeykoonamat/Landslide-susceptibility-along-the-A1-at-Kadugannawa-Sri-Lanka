from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
LABELS = ROOT / "data" / "labels"
SLIDES = ROOT / "data" / "landslides"
PROC = ROOT / "data" / "processed"
OUT = ROOT / "outputs"
for p in (RAW, LABELS, SLIDES, PROC, OUT):
    p.mkdir(parents=True, exist_ok=True)

BBOX = (7.15, 80.36, 7.38, 80.66)
CRS_M = "EPSG:32644"
RES = 30.0

STRETCH_KM = (97.0, 100.0)
COLOMBO_FORT = (6.9344, 79.8428)
KANDY = (7.2936, 80.6350)
KNOWN_KM_POST = None

RAIN_LAT, RAIN_LON = 7.25, 80.50
RAIN_START, RAIN_END = "1990-01-01", "2026-10-01"

NEG_PER_POS = 5
NEG_MIN_DIST_M = 300
NEG_MIN_SLOPE = 5.0
BLOCK_M = 2000
SEED = 42
