from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
STORAGE_DIR = BASE_DIR / "storage"
SCENES_DIR = STORAGE_DIR / "scenes"
CHECKPOINTS_DIR = STORAGE_DIR / "checkpoints"

SCENES_DIR.mkdir(parents=True, exist_ok=True)
CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)

SENTINEL2_BANDS = [
    "B01",
    "B02",
    "B03",
    "B04",
    "B05",
    "B06",
    "B07",
    "B08",
    "B8A",
    "B09",
    "B10",
    "B11",
    "B12",
]

CLOUD_CLASSES = [
    {
        "id": 0,
        "key": "clear_sky",
        "name": "Clear Sky",
        "color": "#10b981",
        "description": "Piksel permukaan bebas awan dan bayangan (M = 0)",
    },
    {
        "id": 1,
        "key": "thick_cloud",
        "name": "Thick Cloud",
        "color": "#ef4444",
        "description": "Awan tebal opak memblokir reflektansi permukaan (M = 1)",
    },
    {
        "id": 2,
        "key": "thin_cloud",
        "name": "Thin Cloud",
        "color": "#f59e0b",
        "description": "Awan tipis / cirrus semitransparan (M = 1)",
    },
    {
        "id": 3,
        "key": "cloud_shadow",
        "name": "Cloud Shadow",
        "color": "#a855f7",
        "description": "Bayangan awan di permukaan bumi (M = 1)",
    },
]

COMPOSITE_PRESETS = {
    "true_color": {
        "label": "True Color (B04 · B03 · B02)",
        "bands": (3, 2, 1),
    },
    "false_color_nir": {
        "label": "False Color NIR (B08 · B04 · B03)",
        "bands": (7, 3, 2),
    },
    "swir_cloud": {
        "label": "SWIR Cloud / Urban (B11 · B08 · B04)",
        "bands": (11, 7, 3),
    },
    "cirrus_b10": {
        "label": "Cirrus & Thin Cloud (B10 · B11 · B02)",
        "bands": (10, 11, 1),
    },
}
