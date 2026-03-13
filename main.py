import ee
import datetime

# Already authenticated — just initialize
ee.Initialize(project="project")

# Parameters 
# Set your region of interest (change coordinates or use a named asset)
ROI = ee.Geometry.Rectangle([-46.92, -23.21, -46.84, -23.15])  # FATEC Jundiaí — tighter ~5×5 km window

CURRENT_YEAR = datetime.datetime.now().year
START_YEAR   = CURRENT_YEAR - 10

# Cloud cover threshold (%)
MAX_CLOUD = 20

# Seasons (Southern Hemisphere — flip if you're in the Northern Hemisphere)
# Summer: Dec–Feb  |  Winter: Jun–Aug
SEASONS = {
    "summer": {"start_month": 12, "end_month":  2},
    "winter": {"start_month":  6, "end_month":  8},
}
 
def get_date_range(year: int, season: str):
    """Return (start_date, end_date) strings for the given year and season."""
    cfg = SEASONS[season]
    if season == "summer":
        # Dec of year → Feb of year+1
        return f"{year}-12-01", f"{year + 1}-02-28"
    else:
        return f"{year}-{cfg['start_month']:02d}-01", f"{year}-{cfg['end_month']:02d}-30"


def best_image(year: int, season: str) -> ee.Image:
    """Return the least cloudy Sentinel-2 image for the season window."""
    start, end = get_date_range(year, season)

    col = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(ROI)
        .filterDate(start, end)
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", MAX_CLOUD))
        .sort("CLOUDY_PIXEL_PERCENTAGE")       # least cloudy first
    )

    # Fallback: if the strict threshold yields nothing, relax it
    size = col.size().getInfo()
    if size == 0:
        col = (
            ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
            .filterBounds(ROI)
            .filterDate(start, end)
            .sort("CLOUDY_PIXEL_PERCENTAGE")
        )
        if col.size().getInfo() == 0:
            return None

    img = col.first().clip(ROI)
    return img.set({
        "year":   year,
        "season": season,
        "date":   img.date().format("YYYY-MM-dd"),
    })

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

# Download images locally 
import os
import geemap

output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "images")
os.makedirs(output_dir, exist_ok=True)

for key, img in images.items():
    if img is None:
        print(f"skip  {key}  (no image available)")
        continue

    out_path = os.path.join(output_dir, f"{key}.tif")
    if os.path.exists(out_path):
        print(f"skip  {key}  (already downloaded)")
        continue

    print(f"↓     {key}  …", end=" ", flush=True)
    try:
        geemap.ee_export_image(
            img.select(["B4", "B3", "B2"]),
            filename=out_path,
            scale=30,
            region=ROI,
            file_per_band=False,
        )
        print("done")
    except Exception as exc:
        print(f"failed ({exc})")

print("\nAll done. Files saved to:", output_dir)