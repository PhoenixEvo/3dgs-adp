# 3DGS Evaluation Protocol - Chuẩn Theo Paper Gốc

## Tổng Quan

Document này giải thích **quy trình evaluation đúng** của 3D Gaussian Splatting theo paper gốc, áp dụng cho Mip-NeRF 360 dataset.

---

## Mip-NeRF 360 Dataset Structure

### Format: COLMAP (NOT NeRF Synthetic)

```
scene/
├── images/                    # All input images
│   ├── IMG_0001.JPG
│   ├── IMG_0002.JPG
│   └── ...
└── sparse/
    └── 0/
        ├── cameras.bin        # Camera intrinsics
        ├── images.bin         # Camera extrinsics + image IDs
        └── points3D.bin       # Initial point cloud (SfM)
```

**QUAN TRỌNG:**
- ❌ **KHÔNG** cần `transforms.json`, `transforms_train.json`, `transforms_test.json`
- ❌ **KHÔNG** cần `test.txt` file
- ✅ Code TỰ ĐỘNG tách train/test từ COLMAP data

---

## Train/Test Split Mechanism

### Khi dùng `--eval` flag:

```python
# Trong dataset_readers.py (dòng 179-191)
if eval:
    if "360" in path:  # Auto-detect Mip-NeRF 360
        llffhold = 8   # LLFF hold-out strategy
    
    if llffhold:
        cam_names = sorted([cam.name for cam in cameras])
        # Every 8th image → test, rest → train
        test_cam_names = [name for idx, name in enumerate(cam_names) if idx % llffhold == 0]
```

**Kết quả:**
- **Test views**: Mỗi ảnh thứ 8 (indices: 0, 8, 16, 24, ...)
- **Train views**: 7/8 ảnh còn lại (indices: 1-7, 9-15, 17-23, ...)

**VD:** 194 ảnh bicycle
- Train: ~169 views (7/8)
- Test: ~25 views (1/8)

---

## 3-Step Evaluation Process

### Step 1: Training với `--eval`

```bash
python train.py \
    -s /path/to/scene \
    -m /path/to/output \
    --iterations 30000 \
    --eval \
    --test_iterations 7000 30000 \
    --save_iterations 15000 30000 \
    --checkpoint_iterations 21000
```

**Điều gì xảy ra:**
1. Code load tất cả cameras từ `sparse/0/images.bin`
2. Tự động tách train/test (LLFF hold-out)
3. **Training chỉ nhìn train views** (optimizer chỉ optimize trên train cameras)
4. Test views được lưu trong scene object (dùng cho evaluation)
5. Tại iterations 7000, 30000: render test views và tính metrics (hiển thị trong logs)

**Output:**
```
output/
├── point_cloud/
│   ├── iteration_15000/
│   │   └── point_cloud.ply
│   └── iteration_30000/
│       └── point_cloud.ply
└── cfg_args  # Lưu config
```

**Training logs hiển thị:**
```
------------LLFF HOLD-------------
[ITER 7000] Evaluating test: L1 0.03792 PSNR 26.37
[ITER 30000] Evaluating test: L1 0.01343 PSNR 35.02
```

### Step 2: Render Test Views

```bash
python render.py -m /path/to/output
```

**Điều gì xảy ra:**
1. Load trained model từ latest iteration (vd: 30000)
2. Load test cameras (đã được save trong training)
3. Render test views từ test camera positions
4. **So sánh** với ground truth test images

**Output:**
```
output/
├── train/
│   └── ours_30000/
│       ├── renders/       # Rendered train views
│       └── gt/            # Ground truth train images
└── test/
    └── ours_30000/
        ├── renders/       # Rendered test views  ← QUAN TRỌNG
        └── gt/            # Ground truth test images ← QUAN TRỌNG
```

**Lưu ý:**
- `train/` folder: render train views (dùng để visual check overfitting)
- `test/` folder: **render test views** (dùng để tính metrics)

### Step 3: Compute Metrics

```bash
python metrics.py -m /path/to/output
```

**Điều gì xảy ra:**
1. Đọc `test/ours_30000/renders/` (model rendered)
2. Đọc `test/ours_30000/gt/` (ground truth)
3. Tính PSNR/SSIM/LPIPS cho **MỖI test view**
4. Average metrics across all test views
5. Lưu vào `results.json`

**Output:**
```json
{
  "ours_30000": {
    "SSIM": 0.8145,
    "PSNR": 26.25,
    "LPIPS": 0.1234
  }
}
```

**Metrics này đo:**
- **Novel view synthesis quality** trên test views
- Model có generalize tốt sang unseen viewpoints không?
- NOT overfitting to training cameras

---

## So Sánh: Với vs Không `--eval`

### ❌ KHÔNG dùng `--eval` (SAI):

```bash
python train.py -s scene -m output --iterations 30000
```

**Điều gì xảy ra:**
- Train trên **TẤT CẢ** images (100% data)
- KHÔNG có test views
- `render.py` không có test cameras → không render test views
- `metrics.py` không tìm thấy `test/` folder → **metrics NaN**

**Khi nào dùng:**
- Khi muốn train final model dùng toàn bộ data
- KHÔNG dùng cho evaluation/benchmarking

### ✅ Dùng `--eval` (ĐÚNG):

```bash
python train.py -s scene -m output --iterations 30000 --eval --test_iterations 7000 30000
```

**Điều gì xảy ra:**
- Train trên **~7/8 train views**
- Reserve ~1/8 test views cho evaluation
- `render.py` render test views
- `metrics.py` tính metrics trên test views → **PSNR/SSIM/LPIPS valid**

**Khi nào dùng:**
- Khi benchmark/compare methods
- Khi đánh giá novel view synthesis
- Khi viết paper với metrics

---

## Common Mistakes & Fixes

### ❌ Mistake 1: Tạo transforms_train.json/transforms_test.json

**Lỗi:**
```python
# Cell tạo transforms.json manually
with open(SCENE_PATH + "/transforms_train.json", "w") as f:
    ...
```

**Tại sao SAI:**
- Mip-NeRF 360 là COLMAP format, KHÔNG phải NeRF Synthetic
- Code không đọc transforms.json cho COLMAP datasets
- Wasted effort, không có tác dụng

**Fix:**
- ✅ XOÁ cell này
- ✅ Dùng `--eval` flag → code tự động tách

### ❌ Mistake 2: Train không có `--eval`

**Lỗi:**
```bash
python train.py -s scene -m output --iterations 30000
# Missing --eval flag
```

**Hậu quả:**
- Train trên 100% data
- Không có test views
- `render.py` không render test views
- `metrics.py` → NaN

**Fix:**
```bash
python train.py -s scene -m output --iterations 30000 --eval --test_iterations 7000 30000
```

### ❌ Mistake 3: Render với `--skip_train` và complex flags

**Lỗi:**
```bash
python render.py -m output -s scene --iteration 30000 --skip_train --eval
```

**Tại sao PHỨC TẠP không cần thiết:**
- `render.py` tự động detect test cameras từ training
- Không cần `-s` (scene path already saved)
- Không cần `--iteration` (tự động dùng latest)
- Không cần `--skip_train` (tự động render cả train và test)

**Fix:**
```bash
python render.py -m output
# Simple và đủ!
```

### ❌ Mistake 4: Kiểm tra metrics sai

**Lỗi:**
```python
# Đọc metrics từ train views
metrics_file = "output/train/ours_30000/metrics.txt"
```

**Tại sao SAI:**
- Train metrics đo overfitting, KHÔNG đo generalization
- Paper metrics PHẢI là test metrics

**Fix:**
```python
# Đọc từ results.json (chứa test metrics)
with open("output/results.json") as f:
    data = json.load(f)
    psnr = data["ours_30000"]["PSNR"]  # Test PSNR
```

---

## Verification Checklist

Sau khi training và evaluation, verify:

### 1. Training logs có `LLFF HOLD` message

```
------------LLFF HOLD-------------
```

- ✅ Có → train/test split đã được enable
- ❌ Không có → quên `--eval` flag

### 2. Test folder tồn tại

```
output/test/ours_30000/
├── renders/  (phải có ảnh)
└── gt/       (phải có ảnh)
```

- ✅ Có → render test views thành công
- ❌ Không có → training không dùng `--eval`

### 3. Metrics KHÔNG NaN

```json
{
  "ours_30000": {
    "PSNR": 26.25,  // NOT NaN
    "SSIM": 0.8145,  // NOT NaN
    "LPIPS": 0.1234  // NOT NaN
  }
}
```

- ✅ Valid numbers → evaluation đúng
- ❌ NaN → test folder không có data

### 4. Test metrics hợp lý

**Benchmark Mip-NeRF 360 (30k iterations):**

| Scene | PSNR (dB) | SSIM |
|-------|-----------|------|
| bicycle | 25-26 | 0.75-0.80 |
| garden | 27-28 | 0.85-0.87 |
| bonsai | 31-33 | 0.93-0.95 |

- ✅ Metrics trong range → training tốt
- ❌ Metrics quá thấp/cao → có vấn đề

---

## Best Practices

### 1. Consistency across runs

**Dùng CÙNG protocol cho tất cả experiments:**
- Baseline: `--eval` flag
- ADP variants: `--eval` flag
- Same resolution, same iterations
- Same test split (LLFF hold-out)

### 2. Separate training và final model

**Cho benchmarking/paper:**
```bash
# Training với --eval (cho metrics)
python train.py -s scene -m output_eval --eval --iterations 30000
```

**Cho deployment/demo:**
```bash
# Training không --eval (dùng toàn bộ data)
python train.py -s scene -m output_final --iterations 30000
```

### 3. Log everything

**Trong Colab, save:**
- Training logs (time, VRAM, iterations/s)
- Test metrics (PSNR/SSIM/LPIPS)
- Model stats (num Gaussians, PLY size)
- Render FPS

**Dùng để:**
- Compare baseline vs ADP
- Analyze efficiency/quality trade-off
- Generate paper tables

---

## Summary Commands

**Toàn bộ quy trình đúng:**

```bash
# 1. Training (tự động tách train/test)
python train.py \
    -s datasets/mipnerf360/bicycle \
    -m output/bicycle_baseline \
    --iterations 30000 \
    --eval \
    --test_iterations 7000 30000 \
    --save_iterations 15000 30000 \
    --checkpoint_iterations 21000 \
    --disable_viewer

# 2. Render (tự động render test views)
python render.py -m output/bicycle_baseline

# 3. Metrics (tự động tính trên test views)
python metrics.py -m output/bicycle_baseline

# 4. Check results
cat output/bicycle_baseline/results.json
```

**Expected output:**
- Training: `LLFF HOLD` message
- Render: `test/ours_30000/` folder với renders
- Metrics: Valid PSNR/SSIM/LPIPS (NOT NaN)

---

## FAQ

### Q: Tại sao không dùng transforms.json cho Mip-NeRF 360?

**A:** Mip-NeRF 360 là **COLMAP format** (images.bin/cameras.bin), không phải NeRF Synthetic format (transforms.json). Code 3DGS tự động detect format và load data tương ứng.

### Q: LLFF hold-out có consistent không?

**A:** **KHÔNG hoàn toàn consistent** nếu dataset thay đổi. Mỗi khi thêm/xoá ảnh, split sẽ khác. Nhưng **consistent giữa các runs** trên cùng dataset.

### Q: Có thể custom test split không?

**A:** Có, bằng cách tạo `sparse/0/test.txt` với danh sách test image names. Nhưng dùng LLFF hold-out (auto) đơn giản hơn và consistent với papers.

### Q: Metrics NaN nghĩa là gì?

**A:** Test folder không có data → training không dùng `--eval` hoặc render failed. Fix: train lại với `--eval` flag.

### Q: Train metrics vs Test metrics?

**A:** 
- **Train metrics**: Đo overfitting, KHÔNG dùng cho paper
- **Test metrics**: Đo generalization, DÙNG cho paper benchmarks

**Luôn report test metrics!**

---

**Tóm lại:** Dùng `--eval` flag trong training → code tự động tách train/test → render test views → tính metrics đúng chuẩn paper!

