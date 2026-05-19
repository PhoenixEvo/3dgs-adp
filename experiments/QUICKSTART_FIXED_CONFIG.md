# Quick Start: Chạy Experiments Với Config Đã Fix

**Last updated**: 2025-11-24  
**Mục đích**: Hướng dẫn nhanh để chạy lại experiments với config đã sửa

---

## 🚀 TL;DR

**Vấn đề**: Experiments A-D không prune, ADP có nhiều Gaussian hơn baseline  
**Nguyên nhân**: `combine_opacity=True` + threshold quá cao → overlap ≈ 0  
**Giải pháp**: `combine_opacity=False` (pure density pruning)

---

## ✅ Quick Test (5000 iterations, ~15 phút)

```python
# Trong 3DGS_Training_Colab.ipynb - Cell mới

SCENE_NAME = "bicycle"
ITERATIONS = 5000  # Quick test
EXPERIMENT_NAME = "adp_t005_pure_quicktest"

# ADP Config - FIXED
ADP_DENSITY_THRESHOLD = 0.05
ADP_COMBINE_OPACITY = False  # ⭐ KEY FIX

# Command
python train.py \
    -s /content/drive/MyDrive/3DGS_ADP/datasets/mip-nerf-360/bicycle \
    -m /content/drive/MyDrive/3DGS_ADP/output/bicycle_5k_adp_t005_pure_quicktest \
    --iterations 5000 \
    --eval \
    --test_iterations 2500 5000 \
    --save_iterations 2500 5000 \
    --disable_viewer \
    --resolution 6 \
    --enable_adp \
    --adp_k_neighbors 20 \
    --adp_density_threshold 0.05
    # NOTE: Không có --adp_combine_opacity flag → default False
```

**Expected:**
- Training time: ~15 min
- Final Gaussians: ~1.8-2.0M (so với baseline 5k: ~2.2M)
- PSNR: ~24-25 dB
- Logs sẽ thấy: `ADP: 1000-3000/XXX Gaussians to prune` (không còn 0!)

---

## 🎯 Full Training (7000 iterations, ~35 phút)

```python
# Cell 15 trong notebook (đã có sẵn)

ITERATIONS = 7000
ADP_DENSITY_THRESHOLD = 0.05
ADP_COMBINE_OPACITY = False
--resolution 8

# Chạy Cell 15 trong notebook
```

**Expected:**
- Training time: ~30-35 min
- Final Gaussians: **~2.5M** (baseline: 2.88M, reduction: ~13%)
- PSNR: 25.5-26.0 dB (drop: ~0.3-0.7 dB)
- SSIM: 0.80-0.81 (drop: ~0.01)
- Model size: ~590-620 MB (baseline: 681 MB)

---

## 📊 Kiểm Tra Kết Quả

### 1. Verify Pruning Hoạt Động

**Trong logs, tìm các dòng:**
```
ADP: 1234/2500000 Gaussians to prune (density>0.05)
```

✅ **GOOD**: Số pruned > 1000 mỗi iteration  
❌ **BAD**: Số pruned ≈ 0 (nghĩa là vẫn còn bug)

### 2. Verify Gaussian Count Giảm

```python
# Parse logs hoặc check file .ply
import os
from pathlib import Path

model_path = "/content/drive/MyDrive/3DGS_ADP/output/bicycle_7k_adp_t005_pure_FIXED"
pc_folder = Path(model_path) / "point_cloud"

iterations = sorted([p for p in pc_folder.iterdir() if p.name.startswith("iteration_")])
for it_folder in iterations:
    ply_file = it_folder / "point_cloud.ply"
    if ply_file.exists():
        with open(ply_file, 'rb') as f:
            for line in f:
                if line.startswith(b"element vertex"):
                    num = int(line.split()[-1])
                    print(f"{it_folder.name}: {num:,} Gaussians")
                    break
```

**Expected pattern:**
```
iteration_3500: 1,800,000 Gaussians
iteration_7000: 2,500,000 Gaussians
```

✅ **GOOD**: Final count < baseline  
❌ **BAD**: Final count > baseline (need adjust threshold)

### 3. Verify Metrics

```python
# Cell 12 trong notebook - Render and Evaluate
REPO_PATH = f"{WORKSPACE}/gaussian-splatting"
%cd {REPO_PATH}

OUTPUT_PATH = f"{WORKSPACE}/output/{SCENE_NAME}_{ITERATIONS//1000}k_adp_t005_pure_FIXED"
summary = render_and_evaluate(OUTPUT_PATH, SCENE_PATH)

# Check results
print(f"PSNR: {summary['PSNR']:.2f} dB")
print(f"SSIM: {summary['SSIM']:.4f}")
print(f"Gaussians: {summary['num_gaussians']:,}")
print(f"Size: {summary['model_size_mb']:.2f} MB")
```

**Target metrics:**
- PSNR > 25.0 dB
- SSIM > 0.80
- Gaussians < 2,800,000
- Size < 650 MB

---

## 🔧 Troubleshooting

### Issue 1: Vẫn Không Prune (log shows 0 pruned)

**Possible causes:**
1. Flag `--adp_combine_opacity` vẫn bị set (cần remove)
2. Hardcoded value trong gaussian_model.py chưa được override

**Fix:**
```python
# Verify trong train.py line 57-62
if enable_adp:
    if hasattr(opt, 'adp_combine_opacity'):
        gaussians.adp_combine_opacity = opt.adp_combine_opacity
        print(f"[DEBUG] Set combine_opacity = {gaussians.adp_combine_opacity}")
```

### Issue 2: Vẫn OOM Khi Save

**Fixes đã apply:**
- ✅ Cache clearing trong gaussian_model.py line 268
- ✅ GC collection

**Additional solutions:**
1. Giảm resolution: `--resolution 4` (từ 8)
2. Giảm iterations: `5000` (từ 7000)
3. Tăng pruning: `--adp_density_threshold 0.03`

### Issue 3: Quality Drop Quá Nhiều (PSNR < 24)

**Threshold quá aggressive:**
```python
# Tăng threshold lên
ADP_DENSITY_THRESHOLD = 0.07  # From 0.05
```

**Hoặc combine lại với opacity (nhưng threshold phải thấp):**
```python
ADP_DENSITY_THRESHOLD = 0.001  # Very low
ADP_COMBINE_OPACITY = True
```

---

## 📋 Config Matrix

Bảng tham khảo các configs để test:

| Config | Threshold | Combine Opacity | Expected Reduction | Expected PSNR Drop | Use Case |
|--------|-----------|-----------------|--------------------|--------------------|----------|
| **Conservative** | 0.07 | False | 5-10% | <0.3 dB | High quality priority |
| **Balanced** | 0.05 | False | 10-15% | 0.3-0.7 dB | **Recommended** |
| **Aggressive** | 0.03 | False | 15-20% | 0.7-1.2 dB | High compression priority |
| **Very Aggressive** | 0.02 | False | 20-25% | 1.0-1.5 dB | Extreme compression |

---

## 🎯 Checklist Trước Khi Chạy

- [ ] Đã sửa `gaussian_model.py` với cache clearing
- [ ] Verify config: `combine_opacity=False`
- [ ] Chọn threshold phù hợp (0.05 recommended)
- [ ] Set resolution hợp lý (6-8)
- [ ] Monitor VRAM: `nvidia-smi -l 1` trong terminal riêng
- [ ] Có đủ không gian Drive (>5GB free)

---

## 🚦 After Training

### Baseline Comparison

```python
# So sánh với baseline
import pandas as pd

results = [
    {
        "Method": "Baseline",
        "Gaussians": 2878617,
        "PSNR": 26.27,
        "SSIM": 0.815,
        "Size_MB": 680.83
    },
    {
        "Method": "ADP (Fixed)",
        "Gaussians": summary['num_gaussians'],
        "PSNR": summary['PSNR'],
        "SSIM": summary['SSIM'],
        "Size_MB": summary['model_size_mb']
    }
]

df = pd.DataFrame(results)
df['Reduction %'] = (df.loc[0, 'Gaussians'] - df['Gaussians']) / df.loc[0, 'Gaussians'] * 100
df['PSNR Drop'] = df['PSNR'] - df.loc[0, 'PSNR']

print("\n" + "="*60)
print("COMPARISON: Baseline vs ADP (Fixed)")
print("="*60)
print(df.to_string(index=False))
print("="*60)
```

### Success Criteria

✅ **Pass if:**
- Reduction > 10%
- PSNR drop < 1.0 dB
- SSIM drop < 0.02
- Training completed without OOM

---

## 📞 Support

**Nếu vẫn gặp vấn đề:**

1. Check `DIAGNOSIS_EXPERIMENT_FIXES.md` để hiểu root cause
2. Review logs để tìm error messages
3. Verify config được apply đúng
4. Test với resolution thấp hơn (4-6) và iterations ít hơn (5000)

**Files quan trọng:**
- `3DGS-ADP/DIAGNOSIS_EXPERIMENT_FIXES.md` - Chi tiết diagnosis
- `3DGS-ADP/3DGS_Training_Colab.ipynb` - Notebook với cells đã fix
- `3DGS-ADP/gaussian-splatting/scene/gaussian_model.py` - Code đã patch

---

**Good luck! 🚀**

