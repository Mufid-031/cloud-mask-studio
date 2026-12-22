import base64

import numpy as np
import pytest
import rasterio
import torch
from fastapi.testclient import TestClient
from rasterio.transform import from_origin

import app.main as main_mod
from app.main import app, seg_service
from app.raster import create_sample_sentinel2_geotiff


client = TestClient(app)


@pytest.fixture(autouse=True)
def isolated_storage(tmp_path, monkeypatch):
    scenes_dir = tmp_path / "scenes"
    ckpts_dir = tmp_path / "checkpoints"
    scenes_dir.mkdir(parents=True, exist_ok=True)
    ckpts_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(main_mod, "SCENES_DIR", scenes_dir)
    monkeypatch.setattr(seg_service, "checkpoints_dir", ckpts_dir)
    seg_service.auto_load_from_storage()
    yield


def test_missing_and_corrupt_model_error_handling():
    # 1. Missing model checkpoint -> state == "missing", predict returns 503 cleanly
    h = client.get("/api/health")
    assert h.status_code == 200
    assert h.json()["model"]["ready"] is False
    assert h.json()["model"]["state"] == "missing"

    sample = client.post("/api/scenes/sample", json={"width": 256, "height": 256, "seed": 7})
    assert sample.status_code == 200
    body = sample.json()
    assert body["meta"]["inference"] is None
    assert body["meta"]["inference_error"] is not None

    pred = client.post(f"/api/scenes/{body['scene_id']}/predict")
    assert pred.status_code == 503

    # 2. Corrupt checkpoint file -> state == "error" with descriptive message
    bad_ckpt = seg_service.checkpoints_dir / "best_unet_resnet34_cloudsen12.pth"
    bad_ckpt.write_bytes(b"not-a-valid-pytorch-checkpoint")
    reloaded = client.post("/api/model/reload")
    assert reloaded.status_code == 200
    assert reloaded.json()["model"]["state"] == "error"
    assert reloaded.json()["model"]["ready"] is False


def test_autoload_valid_checkpoint_and_12band_l2a_upload():
    ckpt = seg_service.checkpoints_dir / "best_unet_resnet34_cloudsen12.pth"
    torch.save({"model_state_dict": seg_service.model.state_dict()}, ckpt)

    reloaded = client.post("/api/model/reload")
    assert reloaded.status_code == 200
    assert reloaded.json()["model"]["ready"] is True
    assert reloaded.json()["model"]["state"] == "ready"

    # Build a 12-band Sentinel-2 L2A GeoTIFF with zero NoData borders
    arr12 = np.zeros((12, 128, 128), dtype=np.float32)
    arr12[:, 20:108, 20:108] = 0.15
    with rasterio.MemoryFile() as mem:
        with mem.open(
            driver="GTiff",
            height=128,
            width=128,
            count=12,
            dtype="float32",
            crs="EPSG:32749",
            transform=from_origin(680000.0, 9200000.0, 10.0, 10.0),
        ) as dst:
            dst.write(arr12)
        tif_bytes = mem.read()

    up = client.post(
        "/api/scenes/upload",
        files={"file": ("sentinel2_2021_12bands.tif", tif_bytes, "image/tiff")},
    )
    assert up.status_code == 200
    scene = up.json()
    assert scene["meta"]["is_13band"] is True
    assert scene["meta"]["band_profile"] == "12-band S2 L2A"
    assert scene["meta"]["inference"]["mode"] == "unet_resnet34"

    # Edit mask manually and verify binary + 4-class exports
    raw_mask = np.frombuffer(base64.b64decode(scene["mask_b64"]), dtype=np.uint8).reshape((128, 128)).copy()
    raw_mask[30:50, 30:50] = 2
    upd = client.put(
        f"/api/scenes/{scene['scene_id']}/mask",
        json={"mask_b64": base64.b64encode(raw_mask.tobytes()).decode("ascii")},
    )
    assert upd.status_code == 200

    tif_bin = client.get(f"/api/scenes/{scene['scene_id']}/export/geotiff-binary")
    assert tif_bin.status_code == 200
    with rasterio.MemoryFile(tif_bin.content) as mem:
        with mem.open() as src:
            arr_bin = src.read(1)
            assert np.all(arr_bin[30:50, 30:50] == 1)

    gj = client.get(f"/api/scenes/{scene['scene_id']}/export/geojson")
    assert gj.status_code == 200
    assert gj.json()["type"] == "FeatureCollection"
