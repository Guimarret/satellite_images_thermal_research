"""
converter.py — Convert GeoTIFF satellite images to PNG with contrast stretching.

Uses only Pillow + numpy (already in the project venv).
Reads every .tif from images/ and writes a stretched PNG to images_png/.
"""

import os
import numpy as np
from PIL import Image

# Config 
INPUT_DIR  = os.path.join(os.path.dirname(os.path.abspath(__file__)), "images")
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "images_png")

# Percentile range for linear contrast stretch (2–98 is a common default)
LOW_PCT  = 2
HIGH_PCT = 98
 
def stretch(arr: np.ndarray, low_pct: float = LOW_PCT, high_pct: float = HIGH_PCT) -> np.ndarray:
    """Per-channel percentile linear stretch → uint8."""
    out = np.zeros_like(arr, dtype=np.uint8)
    for c in range(arr.shape[2]):
        band = arr[:, :, c].astype(np.float32)
        lo = np.percentile(band, low_pct)
        hi = np.percentile(band, high_pct)
        if hi == lo:
            out[:, :, c] = 0
        else:
            stretched = (band - lo) / (hi - lo) * 255.0
            out[:, :, c] = np.clip(stretched, 0, 255).astype(np.uint8)
    return out


def convert(tif_path: str, png_path: str) -> None:
    arr = np.array(Image.open(tif_path))

    # Handle single-band (grayscale) or multi-band images
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=2)

    stretched = stretch(arr)
    Image.fromarray(stretched, mode="RGB").save(png_path, format="PNG")

 
def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    tif_files = sorted(f for f in os.listdir(INPUT_DIR) if f.endswith(".tif"))
    if not tif_files:
        print(f"No .tif files found in {INPUT_DIR}")
        return

    print(f"Converting {len(tif_files)} file(s)  →  {OUTPUT_DIR}\n")

    for fname in tif_files:
        stem     = os.path.splitext(fname)[0]
        in_path  = os.path.join(INPUT_DIR, fname)
        out_path = os.path.join(OUTPUT_DIR, f"{stem}.png")

        if os.path.exists(out_path):
            print(f"skip  {fname}  (already converted)")
            continue

        print(f"→  {fname}  … ", end="", flush=True)
        try:
            convert(in_path, out_path)
            print("done")
        except Exception as exc:
            print(f"failed ({exc})")

    print("\nAll done.")


if __name__ == "__main__":
    main()
