"""
thermal.py — Download Landsat 8/9 thermal (TIRS) images and convert to
             colormapped PNG using a thermal palette (blue→red).

Dataset : LANDSAT/LC08/C02/T1_L2  (Landsat 8) and
          LANDSAT/LC09/C02/T1_L2  (Landsat 9)
Band    : ST_B10  (Surface Temperature, scale factor → Kelvin → Celsius)
Scale   : 30 m/pixel  (resampled from 100 m TIRS native)
ROI     : Tighter window centred on FATEC Jundiaí for more proximity
"""

import os
import datetime

import ee
import geemap
import numpy as np
import tifffile
from PIL import Image

# ── Earth Engine ──────────────────────────────────────────────────────────────
ee.Initialize(project="project")

# ── Parameters ────────────────────────────────────────────────────────────────
# Tighter ROI — roughly 5×5 km around FATEC Jundiaí (-23.180109, -46.883446)
ROI = ee.Geometry.Rectangle([-46.92, -23.21, -46.84, -23.15])

CURRENT_YEAR = datetime.datetime.now().year
START_YEAR   = CURRENT_YEAR - 10

MAX_CLOUD = 30   # Landsat has lower revisit frequency → slightly relaxed

SEASONS = {
    "summer": {"start_month": 12, "end_month":  2},
    "winter": {"start_month":  6, "end_month":  8},
}

OUTPUT_DIR     = os.path.join(os.path.dirname(os.path.abspath(__file__)), "images_thermal")
OUTPUT_PNG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "images_thermal_png")

# ST_B10 scale / offset as per Landsat Collection 2 Level-2
ST_SCALE  = 0.00341802
ST_OFFSET = 149.0        # result is Kelvin; subtract 273.15 for Celsius


# ── Helpers ───────────────────────────────────────────────────────────────────
def get_date_range(year: int, season: str):
    cfg = SEASONS[season]
    if season == "summer":
        return f"{year}-12-01", f"{year + 1}-02-28"
    return (
        f"{year}-{cfg['start_month']:02d}-01",
        f"{year}-{cfg['end_month']:02d}-30",
    )


def landsat_collection(start: str, end: str) -> ee.ImageCollection:
    """Merge Landsat 8 and 9 collections, filtered by date and ROI."""
    l8 = (
        ee.ImageCollection("LANDSAT/LC08/C02/T1_L2")
        .filterBounds(ROI)
        .filterDate(start, end)
        .filter(ee.Filter.lt("CLOUD_COVER", MAX_CLOUD))
    )
    l9 = (
        ee.ImageCollection("LANDSAT/LC09/C02/T1_L2")
        .filterBounds(ROI)
        .filterDate(start, end)
        .filter(ee.Filter.lt("CLOUD_COVER", MAX_CLOUD))
    )
    return l8.merge(l9).sort("CLOUD_COVER")


def surface_temp_celsius(img: ee.Image) -> ee.Image:
    """Convert ST_B10 raw DN to degrees Celsius."""
    st = img.select("ST_B10").multiply(ST_SCALE).add(ST_OFFSET).subtract(273.15)
    return ee.Image(st.rename("LST_C").copyProperties(img, img.propertyNames()))


def best_image(year: int, season: str):
    start, end = get_date_range(year, season)
    col = landsat_collection(start, end)

    if col.size().getInfo() == 0:
        # Relax cloud threshold completely
        col = (
            ee.ImageCollection("LANDSAT/LC08/C02/T1_L2")
            .filterBounds(ROI)
            .filterDate(start, end)
            .merge(
                ee.ImageCollection("LANDSAT/LC09/C02/T1_L2")
                .filterBounds(ROI)
                .filterDate(start, end)
            )
            .sort("CLOUD_COVER")
        )
        if col.size().getInfo() == 0:
            return None

    raw = col.first().clip(ROI)
    img = surface_temp_celsius(raw)
    return img.set({
        "year":   year,
        "season": season,
        "date":   raw.date().format("YYYY-MM-dd"),
    })


# ── Colormap (blue → cyan → yellow → red, classic thermal) ────────────────────
def apply_thermal_colormap(tif_path: str, png_path: str) -> None:
    arr = tifffile.imread(tif_path).astype(np.float32)

    # Remove nodata (very large or zero values from masked pixels)
    valid = arr[arr > -100]
    if valid.size == 0:
        print("  (no valid pixels — skipping colormap)")
        return

    lo, hi = np.percentile(valid, 2), np.percentile(valid, 98)
    norm = np.clip((arr - lo) / (hi - lo + 1e-6), 0.0, 1.0)

    # Build a simple 4-stop thermal gradient
    # 0.00 → dark blue  (0,   0, 128)
    # 0.33 → cyan       (0, 255, 255)
    # 0.66 → yellow     (255, 255, 0)
    # 1.00 → red        (255,   0,   0)
    stops = [
        (0.00, np.array([0,   0,   128], dtype=np.float32)),
        (0.33, np.array([0,   255, 255], dtype=np.float32)),
        (0.66, np.array([255, 255,   0], dtype=np.float32)),
        (1.00, np.array([255,   0,   0], dtype=np.float32)),
    ]

    rgb = np.zeros((*norm.shape, 3), dtype=np.float32)
    for i in range(len(stops) - 1):
        t0, c0 = stops[i]
        t1, c1 = stops[i + 1]
        mask = (norm >= t0) & (norm <= t1)
        frac = np.where(mask, (norm - t0) / (t1 - t0), 0.0)[..., np.newaxis]
        blend = c0 + frac * (c1 - c0)
        rgb += blend * mask[..., np.newaxis]

    Image.fromarray(rgb.clip(0, 255).astype(np.uint8), mode="RGB").save(png_path, format="PNG")


# ── Main ──────────────────────────────────────────────────────────────────────
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(OUTPUT_PNG_DIR, exist_ok=True)

images = {}

for year in range(START_YEAR, CURRENT_YEAR):
    for season in ("summer", "winter"):
        key = f"{year}_{season}"
        try:
            img = best_image(year, season)
            if img is None:
                print(f"✗  {year} {season:<6}  →  no image (empty collection)")
                continue
            images[key] = img
            date_str = img.get("date").getInfo()
            print(f"✓  {year} {season:<6}  →  {date_str}")
        except Exception as exc:
            print(f"✗  {year} {season:<6}  →  no image ({exc})")

print(f"\nTotal images collected: {len(images)}")

# Download TIF files
for key, img in images.items():
    out_path = os.path.join(OUTPUT_DIR, f"{key}.tif")
    if os.path.exists(out_path):
        print(f"skip  {key}  (already downloaded)")
        continue

    print(f"↓     {key}  …", end=" ", flush=True)
    try:
        geemap.ee_export_image(
            img.select("LST_C"),
            filename=out_path,
            scale=30,
            region=ROI,
            file_per_band=False,
        )
        print("done")
    except Exception as exc:
        print(f"failed ({exc})")

# Convert TIF → PNG with thermal colormap
print("\nConverting to thermal PNG…\n")
for fname in sorted(f for f in os.listdir(OUTPUT_DIR) if f.endswith(".tif")):
    stem     = os.path.splitext(fname)[0]
    in_path  = os.path.join(OUTPUT_DIR, fname)
    out_path = os.path.join(OUTPUT_PNG_DIR, f"{stem}.png")

    if os.path.exists(out_path):
        print(f"skip  {fname}  (already converted)")
        continue

    print(f"→  {fname}  … ", end="", flush=True)
    try:
        apply_thermal_colormap(in_path, out_path)
        print("done")
    except Exception as exc:
        print(f"failed ({exc})")

print("\nAll done.")
print(f"  TIF  → {OUTPUT_DIR}")
print(f"  PNG  → {OUTPUT_PNG_DIR}")
