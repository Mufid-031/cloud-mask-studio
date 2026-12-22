from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from PIL import Image
from rasterio.features import shapes
from rasterio.transform import from_origin

from .config import CLOUD_CLASSES, COMPOSITE_PRESETS
from .model import normalize_sentinel2


def load_uploaded_raster(file_bytes: bytes, filename: str) -> tuple[np.ndarray, dict[str, Any]]:
    """Load 13-band L1C, 12-band L2A Sentinel-2 GeoTIFF, or fallback RGB into (13, H, W) + metadata."""
    ext = Path(filename).suffix.lower()
    if ext in {".tif", ".tiff"}:
        with rasterio.MemoryFile(file_bytes) as memfile:
            with memfile.open() as src:
                data = src.read()
                bands, height, width = data.shape
                if bands == 13:
                    arr_13 = data.astype(np.float32)
                    band_profile = "13-band S2 L1C"
                    is_13band = True
                elif bands == 12:
                    # Sentinel-2 L2A omits B10 (index 10): [B01..B09, B11, B12]
                    arr_13 = np.zeros((13, height, width), dtype=np.float32)
                    arr_13[0:10] = data[0:10].astype(np.float32)
                    arr_13[11:13] = data[10:12].astype(np.float32)
                    band_profile = "12-band S2 L2A"
                    is_13band = True
                elif bands >= 3:
                    arr_13 = np.zeros((13, height, width), dtype=np.float32)
                    arr_13[3] = data[0]
                    arr_13[2] = data[1]
                    arr_13[1] = data[2]
                    if bands >= 4:
                        arr_13[7] = data[3]
                    band_profile = f"{bands}-band RGB"
                    is_13band = False
                else:
                    raise ValueError(f"GeoTIFF harus memiliki 13, 12, atau minimal 3 band (ditemukan {bands}).")

                if src.nodata is not None:
                    nodata_mask = np.all(data == src.nodata, axis=0)
                    arr_13[:, nodata_mask] = 0.0

                meta = {
                    "filename": filename,
                    "width": int(width),
                    "height": int(height),
                    "original_bands": int(bands),
                    "band_profile": band_profile,
                    "is_13band": is_13band,
                    "crs": src.crs.to_string() if src.crs else None,
                    "transform": list(src.transform)[:6] if src.transform else None,
                    "dtype": str(src.dtypes[0]),
                }
                return arr_13, meta

    img = Image.open(io.BytesIO(file_bytes)).convert("RGB")
    rgb = np.asarray(img, dtype=np.float32) / 255.0
    height, width, _ = rgb.shape
    arr_13 = np.zeros((13, height, width), dtype=np.float32)
    arr_13[3] = rgb[:, :, 0] * 0.45
    arr_13[2] = rgb[:, :, 1] * 0.45
    arr_13[1] = rgb[:, :, 2] * 0.45
    arr_13[7] = rgb[:, :, 1] * 0.50
    arr_13[11] = rgb[:, :, 0] * 0.30
    meta = {
        "filename": filename,
        "width": int(width),
        "height": int(height),
        "original_bands": 3,
        "band_profile": "RGB Image",
        "is_13band": False,
        "crs": None,
        "transform": None,
        "dtype": "uint8",
    }
    return arr_13, meta


def render_composite_png(image_chw: np.ndarray, preset: str = "true_color") -> bytes:
    """Render a Sentinel-2 3-band composite as RGB PNG bytes, ignoring zero NoData borders in stretch."""
    if preset not in COMPOSITE_PRESETS:
        preset = "true_color"
    norm = normalize_sentinel2(image_chw)
    b_idx = COMPOSITE_PRESETS[preset]["bands"]
    rgb = np.stack([norm[b_idx[0]], norm[b_idx[1]], norm[b_idx[2]]], axis=-1)
    valid = np.any(norm > 1e-6, axis=0)

    out = np.zeros_like(rgb, dtype=np.uint8)
    for c in range(3):
        ch = rgb[:, :, c]
        vals = ch[valid] if np.any(valid) else ch.ravel()
        lo = float(np.percentile(vals, 1.5))
        hi = float(np.percentile(vals, 99.0))
        if hi - lo < 1e-5:
            scaled = np.clip(ch * 2.5, 0.0, 1.0)
        else:
            scaled = np.clip((ch - lo) / (hi - lo), 0.0, 1.0)
        out[:, :, c] = (np.power(scaled, 0.88) * 255.0).astype(np.uint8)
        out[:, :, c][~valid] = 242  # Light neutral background matching light UI

    buf = io.BytesIO()
    Image.fromarray(out, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def compute_mask_stats(mask_hw: np.ndarray) -> dict[str, Any]:
    total = int(mask_hw.size)
    counts = np.bincount(mask_hw.ravel(), minlength=4)[:4]
    per_class = []
    for cls in CLOUD_CLASSES:
        cid = cls["id"]
        cnt = int(counts[cid])
        per_class.append(
            {
                "id": cid,
                "key": cls["key"],
                "name": cls["name"],
                "color": cls["color"],
                "pixels": cnt,
                "percent": round((cnt / total) * 100.0, 2) if total else 0.0,
            }
        )
    occluded = int(total - counts[0])
    return {
        "total_pixels": total,
        "occluded_pixels": occluded,
        "occluded_percent": round((occluded / total) * 100.0, 2) if total else 0.0,
        "classes": per_class,
    }


def export_mask_geotiff(mask_hw: np.ndarray, meta: dict[str, Any], binary: bool = False) -> bytes:
    arr = (mask_hw > 0).astype(np.uint8) if binary else mask_hw.astype(np.uint8)
    height, width = arr.shape
    crs = meta.get("crs")
    tf_vals = meta.get("transform")
    transform = rasterio.Affine(*tf_vals) if tf_vals and len(tf_vals) == 6 else from_origin(0, 0, 10, 10)

    with rasterio.MemoryFile() as memfile:
        with memfile.open(
            driver="GTiff",
            height=height,
            width=width,
            count=1,
            dtype="uint8",
            crs=crs,
            transform=transform,
            compress="lzw",
        ) as dst:
            dst.write(arr, 1)
            dst.update_tags(
                mask_type="binary_occlusion_M" if binary else "cloudsen12_4class",
                classes="0:ClearSky,1:Occluded" if binary else "0:ClearSky,1:ThickCloud,2:ThinCloud,3:CloudShadow",
            )
        return memfile.read()


def export_mask_png(mask_hw: np.ndarray) -> bytes:
    img = Image.fromarray(mask_hw.astype(np.uint8), mode="P")
    palette: list[int] = []
    for c in CLOUD_CLASSES:
        hx = c["color"]
        palette.extend([int(hx[1:3], 16), int(hx[3:5], 16), int(hx[5:7], 16)])
    palette.extend([0] * (768 - len(palette)))
    img.putpalette(palette)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def export_polygons_geojson(mask_hw: np.ndarray, meta: dict[str, Any]) -> dict[str, Any]:
    tf_vals = meta.get("transform")
    transform = rasterio.Affine(*tf_vals) if tf_vals and len(tf_vals) == 6 else rasterio.Affine.identity()
    class_map = {c["id"]: c for c in CLOUD_CLASSES}

    features: list[dict[str, Any]] = []
    for geom, val in shapes(mask_hw.astype(np.uint8), mask=(mask_hw > 0), transform=transform):
        cid = int(val)
        cls = class_map.get(cid)
        if not cls:
            continue
        features.append(
            {
                "type": "Feature",
                "properties": {
                    "class_id": cid,
                    "class_key": cls["key"],
                    "class_name": cls["name"],
                    "color": cls["color"],
                },
                "geometry": geom,
            }
        )

    return {
        "type": "FeatureCollection",
        "metadata": {
            "filename": meta.get("filename"),
            "width": meta.get("width"),
            "height": meta.get("height"),
            "crs": meta.get("crs"),
        },
        "features": features,
    }


def create_sample_sentinel2_geotiff(width: int = 256, height: int = 256, seed: int = 42) -> bytes:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    xn = xx / width
    yn = yy / height

    arr = np.zeros((13, height, width), dtype=np.float32)
    base_veg = [0.035, 0.040, 0.065, 0.042, 0.090, 0.220, 0.270, 0.310, 0.295, 0.080, 0.004, 0.160, 0.085]
    for b, val in enumerate(base_veg):
        arr[b] = val

    river = np.abs((yn - 0.18) - 0.55 * xn) < 0.065
    water_spec = [0.04, 0.055, 0.070, 0.038, 0.028, 0.020, 0.018, 0.015, 0.014, 0.010, 0.002, 0.010, 0.007]
    for b, val in enumerate(water_spec):
        arr[b][river] = val

    urban = (xn > 0.62) & (xn < 0.90) & (yn > 0.55) & (yn < 0.88)
    urban_spec = [0.11, 0.14, 0.16, 0.18, 0.19, 0.20, 0.21, 0.22, 0.22, 0.09, 0.005, 0.26, 0.23]
    for b, val in enumerate(urban_spec):
        arr[b][urban] = val

    texture = np.sin(xn * 18.0) * np.cos(yn * 16.0) * 0.015 + rng.normal(0.0, 0.006, (height, width)).astype(np.float32)
    arr += texture[None, :, :]

    c1 = ((xn - 0.34) ** 2 / 0.022 + (yn - 0.33) ** 2 / 0.016)
    c2 = ((xn - 0.68) ** 2 / 0.012 + (yn - 0.24) ** 2 / 0.010)
    thick_alpha = np.clip(np.maximum(1.0 - c1, 1.0 - c2) * 1.45, 0.0, 1.0)
    thick_mask = thick_alpha > 0.42
    for b in range(13):
        target_val = 0.72 if b != 10 else 0.055
        arr[b] = arr[b] * (1.0 - thick_alpha) + target_val * thick_alpha

    thin_dist = ((xn - 0.50) ** 2 / 0.09 + (yn - 0.62) ** 2 / 0.045)
    thin_alpha = np.clip((1.0 - thin_dist) * 0.65, 0.0, 0.55) * (~thick_mask)
    for b in range(13):
        if b == 10:
            arr[b] += thin_alpha * 0.065
        elif b in (0, 1, 2, 3):
            arr[b] += thin_alpha * 0.24
        else:
            arr[b] += thin_alpha * 0.14

    sh1 = ((xn - 0.43) ** 2 / 0.020 + (yn - 0.44) ** 2 / 0.014) < 0.75
    sh2 = ((xn - 0.76) ** 2 / 0.011 + (yn - 0.34) ** 2 / 0.009) < 0.70
    shadow_mask = (sh1 | sh2) & (~thick_mask)
    arr[:, shadow_mask] *= 0.22

    arr = np.clip(arr, 0.0, 1.5).astype(np.float32)

    transform = from_origin(680000.0, 9200000.0, 10.0, 10.0)
    with rasterio.MemoryFile() as memfile:
        with memfile.open(
            driver="GTiff",
            height=height,
            width=width,
            count=13,
            dtype="float32",
            crs="EPSG:32749",
            transform=transform,
            compress="lzw",
        ) as dst:
            dst.write(arr)
        return memfile.read()
