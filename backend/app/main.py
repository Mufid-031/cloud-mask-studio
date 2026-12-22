from __future__ import annotations

import base64
import json
import uuid
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, Field

from .config import CLOUD_CLASSES, COMPOSITE_PRESETS, SCENES_DIR, SENTINEL2_BANDS
from .model import CloudSegmentationService, ModelNotReadyError
from .raster import (
    compute_mask_stats,
    create_sample_sentinel2_geotiff,
    export_mask_geotiff,
    export_mask_png,
    export_polygons_geojson,
    load_uploaded_raster,
    render_composite_png,
)

app = FastAPI(
    title="CloudMask Studio API",
    description="Sentinel-2 Hybrid U-Net ResNet-34 (CloudSEN12 4-Class) + HITL Mask Editor",
    version="1.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

seg_service = CloudSegmentationService()


class MaskUpdateRequest(BaseModel):
    mask_b64: str


class SampleSceneRequest(BaseModel):
    width: int = Field(default=256, ge=128, le=1024)
    height: int = Field(default=256, ge=128, le=1024)
    seed: int = Field(default=42)


def _scene_dir(scene_id: str) -> Path:
    if not scene_id.replace("-", "").isalnum():
        raise HTTPException(status_code=400, detail="Invalid scene ID")
    d = SCENES_DIR / scene_id
    if not d.exists():
        raise HTTPException(status_code=404, detail="Scene tidak ditemukan")
    return d


def _load_scene_state(scene_id: str) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    d = _scene_dir(scene_id)
    image_chw = np.load(d / "image.npy")
    mask_hw = np.load(d / "mask.npy")
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    return image_chw, mask_hw, meta


def _save_scene_state(
    scene_id: str,
    image_chw: np.ndarray,
    mask_hw: np.ndarray,
    meta: dict[str, Any],
) -> None:
    d = SCENES_DIR / scene_id
    d.mkdir(parents=True, exist_ok=True)
    np.save(d / "image.npy", image_chw.astype(np.float32))
    np.save(d / "mask.npy", mask_hw.astype(np.uint8))
    (d / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def _scene_summary(scene_id: str, mask_hw: np.ndarray, meta: dict[str, Any]) -> dict[str, Any]:
    return {
        "scene_id": scene_id,
        "meta": meta,
        "stats": compute_mask_stats(mask_hw),
        "mask_b64": base64.b64encode(mask_hw.astype(np.uint8).tobytes()).decode("ascii"),
    }


def _run_initial_inference(image_chw: np.ndarray, meta: dict[str, Any]) -> np.ndarray:
    """Run backend U-Net if ready; otherwise initialize Clear Sky mask and record error cleanly."""
    _, h, w = image_chw.shape
    try:
        mask_hw, infer_info = seg_service.predict(image_chw)
        meta["inference"] = infer_info
        meta["inference_error"] = None
        return mask_hw
    except ModelNotReadyError as exc:
        meta["inference"] = None
        meta["inference_error"] = str(exc)
        return np.zeros((h, w), dtype=np.uint8)
    except Exception as exc:
        meta["inference"] = None
        meta["inference_error"] = f"Kesalahan inferensi model: {exc}"
        return np.zeros((h, w), dtype=np.uint8)


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "classes": CLOUD_CLASSES,
        "bands": SENTINEL2_BANDS,
        "presets": {k: v["label"] for k, v in COMPOSITE_PRESETS.items()},
        "model": seg_service.status(),
    }


@app.post("/api/model/reload")
def reload_backend_model() -> dict[str, Any]:
    status = seg_service.auto_load_from_storage()
    return {"model": status}


@app.get("/api/scenes")
def list_scenes() -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for d in sorted(SCENES_DIR.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        if not d.is_dir() or not (d / "meta.json").exists():
            continue
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        mask_hw = np.load(d / "mask.npy")
        items.append(
            {
                "scene_id": d.name,
                "meta": meta,
                "stats": compute_mask_stats(mask_hw),
            }
        )
    return items


@app.post("/api/scenes/sample")
def create_sample_scene(req: SampleSceneRequest) -> dict[str, Any]:
    raw_tiff = create_sample_sentinel2_geotiff(width=req.width, height=req.height, seed=req.seed)
    image_chw, meta = load_uploaded_raster(raw_tiff, f"sample_s2_{req.width}x{req.height}_s{req.seed}.tif")
    mask_hw = _run_initial_inference(image_chw, meta)
    scene_id = uuid.uuid4().hex[:12]
    _save_scene_state(scene_id, image_chw, mask_hw, meta)
    return _scene_summary(scene_id, mask_hw, meta)


@app.post("/api/scenes/upload")
async def upload_scene(file: UploadFile = File(...)) -> dict[str, Any]:
    if not file.filename:
        raise HTTPException(status_code=400, detail="Nama file kosong")
    content = await file.read()
    try:
        image_chw, meta = load_uploaded_raster(content, file.filename)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Gagal membaca citra: {exc}") from exc

    mask_hw = _run_initial_inference(image_chw, meta)
    scene_id = uuid.uuid4().hex[:12]
    _save_scene_state(scene_id, image_chw, mask_hw, meta)
    return _scene_summary(scene_id, mask_hw, meta)


@app.get("/api/scenes/{scene_id}")
def get_scene(scene_id: str) -> dict[str, Any]:
    _, mask_hw, meta = _load_scene_state(scene_id)
    return _scene_summary(scene_id, mask_hw, meta)


@app.get("/api/scenes/{scene_id}/preview")
def get_scene_preview(
    scene_id: str,
    preset: str = Query(default="true_color"),
) -> Response:
    image_chw, _, _ = _load_scene_state(scene_id)
    png_bytes = render_composite_png(image_chw, preset=preset)
    return Response(content=png_bytes, media_type="image/png")


@app.post("/api/scenes/{scene_id}/predict")
def rerun_prediction(scene_id: str) -> dict[str, Any]:
    image_chw, _, meta = _load_scene_state(scene_id)
    try:
        mask_hw, infer_info = seg_service.predict(image_chw)
    except ModelNotReadyError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Gagal menjalankan inferensi U-Net: {exc}") from exc

    meta["inference"] = infer_info
    meta["inference_error"] = None
    _save_scene_state(scene_id, image_chw, mask_hw, meta)
    return _scene_summary(scene_id, mask_hw, meta)


@app.put("/api/scenes/{scene_id}/mask")
def update_mask(scene_id: str, req: MaskUpdateRequest) -> dict[str, Any]:
    image_chw, old_mask, meta = _load_scene_state(scene_id)
    h, w = old_mask.shape
    try:
        raw = base64.b64decode(req.mask_b64)
        arr = np.frombuffer(raw, dtype=np.uint8)
        if arr.size != h * w:
            raise ValueError(f"Expected {h * w} mask bytes, got {arr.size}")
        if int(arr.max()) > 3:
            raise ValueError("Mask values must be in {0, 1, 2, 3}")
        new_mask = arr.reshape((h, w)).copy()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Mask payload tidak valid: {exc}") from exc

    meta["edited_manually"] = True
    _save_scene_state(scene_id, image_chw, new_mask, meta)
    return _scene_summary(scene_id, new_mask, meta)


@app.get("/api/scenes/{scene_id}/export/{fmt}")
def export_mask(scene_id: str, fmt: str) -> Response:
    _, mask_hw, meta = _load_scene_state(scene_id)
    stem = Path(meta.get("filename", scene_id)).stem

    if fmt == "geotiff-4class":
        data = export_mask_geotiff(mask_hw, meta, binary=False)
        return Response(
            content=data,
            media_type="image/tiff",
            headers={"Content-Disposition": f'attachment; filename="{stem}_mask_4class.tif"'},
        )
    if fmt == "geotiff-binary":
        data = export_mask_geotiff(mask_hw, meta, binary=True)
        return Response(
            content=data,
            media_type="image/tiff",
            headers={"Content-Disposition": f'attachment; filename="{stem}_mask_binary_M.tif"'},
        )
    if fmt == "png-4class":
        data = export_mask_png(mask_hw)
        return Response(
            content=data,
            media_type="image/png",
            headers={"Content-Disposition": f'attachment; filename="{stem}_mask_4class.png"'},
        )
    if fmt == "geojson":
        gj = export_polygons_geojson(mask_hw, meta)
        return JSONResponse(
            content=gj,
            headers={"Content-Disposition": f'attachment; filename="{stem}_polygons.geojson"'},
        )

    raise HTTPException(status_code=400, detail=f"Format ekspor tidak dikenali: {fmt}")
