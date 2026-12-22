# CloudMask Studio

Web app anotasi dan segmentasi awan Sentinel-2 (4 kelas `CloudSEN12`: *Clear Sky*, *Thick Cloud*, *Thin Cloud*, *Cloud Shadow*) berbasis **Hybrid U-Net ResNet-34**.

## Struktur Proyek
- `training/` — Kode pelatihan **Hybrid U-Net ResNet-34** pada dataset `CloudSEN12` L1C subset `high`:
  - `train_unet_cloudsen12.py` (CLI training script lokal/server)
  - `Train_Hybrid_UNet_ResNet34_CloudSEN12.ipynb` (Notebook siap jalan untuk Google Colab Pro)
  - `dataset.py`, `losses.py` (*Combined Focal + Dice Loss*), `metrics.py` (`mIoU`, `OA_det`, `Precision`, `Recall`, `F1`)
- `backend/` — Server FastAPI yang otomatis memuat bobot `.pth` dari `backend/storage/checkpoints/best_unet_resnet34_cloudsen12.pth` (dengan penanganan error jelas bila model belum ada atau rusak).
- `frontend/` — Editor kanvas bersih bertema terang (*Light Theme*) dengan alat `Pan`, `Brush`, `Eraser`, `Polygon`, `Fill Region`, dan ekspor GeoTIFF / PNG / GeoJSON.

## 1. Melatih Model Hybrid U-Net ResNet-34

### Via Google Colab Pro (Direkomendasikan)
Buka `training/Train_Hybrid_UNet_ResNet34_CloudSEN12.ipynb`, jalankan seluruh cell, lalu simpan file `best_unet_resnet34_cloudsen12.pth` ke:
```
backend/storage/checkpoints/best_unet_resnet34_cloudsen12.pth
```

### Via CLI Lokal
```bash
cd backend
.venv/bin/python ../training/train_unet_cloudsen12.py --data-dir /path/ke/cloudsen12_high --epochs 40 --batch-size 8
```
Secara default hasil terbaik langsung disimpan ke `backend/storage/checkpoints/best_unet_resnet34_cloudsen12.pth`.

## 2. Menjalankan Web App

```bash
./start.sh
```
Buka `http://127.0.0.1:5173`. Jika file bobot belum ada di `backend/storage/checkpoints/`, aplikasi akan menampilkan pesan status yang jelas dan tetap mengizinkan anotasi manual atau memuat ulang model lewat tombol **Reload** setelah file bobot diletakkan.
