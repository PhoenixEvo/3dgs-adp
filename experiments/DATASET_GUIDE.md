# Dataset Guide: NeRF Synthetic vs Mip-NeRF 360

## Tổng Quan

### NeRF Synthetic Dataset (Cho Benchmark Metrics)

**Mục đích**: Standard benchmark để so sánh với papers (3DGS, NeRF, etc.)

**Đặc điểm**:
- ✅ **Fixed train/test split**: 100 training views, 200 test views
- ✅ **Consistent evaluation**: Cùng split với papers → metrics comparable
- ✅ **8 scenes**: chair, drums, ficus, hotdog, lego, materials, mic, ship
- ✅ **Synthetic data**: Rendered từ Blender, clean và controlled
- ✅ **Standard protocol**: Papers đều report trên dataset này

**Khi nào dùng**:
- **Benchmark metrics** cho paper
- **So sánh với literature** (3DGS paper, NeRF papers)
- **Ablation studies** (cần consistent evaluation)

---

### Mip-NeRF 360 Dataset (Cho Qualitative Results)

**Mục đích**: Real-world scenes để show qualitative results

**Đặc điểm**:
- ✅ **Real-world complexity**: Outdoor/indoor scenes, challenging
- ✅ **Visual quality**: Tốt để show rendering quality
- ⚠️ **No fixed split**: Dùng LLFF hold (every 8th image) → không consistent
- ⚠️ **Different scenes**: Mỗi paper có thể dùng split khác nhau

**Khi nào dùng**:
- **Qualitative evaluation**: Show visual quality
- **Real-world testing**: Test robustness
- **Demo results**: For presentations, supplementary materials

---

## So Sánh Chi Tiết

| Aspect | NeRF Synthetic | Mip-NeRF 360 |
|--------|----------------|--------------|
| **Dataset Type** | Synthetic (Blender) | Real-world (COLMAP) |
| **Scenes** | 8 scenes (fixed) | ~10 scenes (varies) |
| **Train Views** | 100 (fixed) | ~150-200 (varies) |
| **Test Views** | 200 (fixed) | ~20-30 (LLFF hold) |
| **Split** | Fixed (`transforms_train.json`, `transforms_test.json`) | LLFF hold (every 8th) |
| **Metrics Comparable** | ✅ Yes (standard benchmark) | ⚠️ Limited (split varies) |
| **Use Case** | Benchmark, paper tables | Qualitative, visual results |
| **3DGS Paper** | ✅ Reported | ✅ Reported (separate) |

---

## Setup NeRF Synthetic Dataset

### Download

**Option 1: Download từ NeRF official**
```bash
# Download từ NeRF repository
wget https://drive.google.com/file/d/18JxhpWD-4ZmuFKLzKlAw-w5PpzZxXOcG/view?usp=sharing
# Extract to datasets/nerf_synthetic/
```

**Option 2: Download từ 3DGS repo**
```bash
# 3DGS có link trong README
# Check: gaussian-splatting/README.md
```

**Option 3: Colab download**
```python
# In Colab cell
!wget https://drive.google.com/uc?id=18JxhpWD-4ZmuFKLzKlAw-w5PpzZxXOcG -O nerf_synthetic.zip
!unzip -q nerf_synthetic.zip -d datasets/
!rm nerf_synthetic.zip
```

### Structure

```
datasets/
└── nerf_synthetic/
    ├── chair/
    │   ├── transforms_train.json  ← Training cameras (100 views)
    │   ├── transforms_test.json   ← Test cameras (200 views)
    │   ├── images/                ← All images
    │   └── points3d.ply           ← Optional: initial point cloud
    ├── drums/
    ├── ficus/
    ├── hotdog/
    ├── lego/                      ← Most common for testing
    ├── materials/
    ├── mic/
    └── ship/
```

### Verify Dataset

```python
import json
import os

scene_path = "datasets/nerf_synthetic/lego"

# Check train/test files
train_file = f"{scene_path}/transforms_train.json"
test_file = f"{scene_path}/transforms_test.json"

if os.path.exists(train_file):
    with open(train_file, 'r') as f:
        train_data = json.load(f)
    print(f"Train views: {len(train_data['frames'])}")
    
if os.path.exists(test_file):
    with open(test_file, 'r') as f:
        test_data = json.load(f)
    print(f"Test views: {len(test_data['frames'])}")
```

---

## Training với NeRF Synthetic

### Command Format

```bash
python train.py \
    -s datasets/nerf_synthetic/lego \
    -m output/lego_baseline \
    --iterations 30000 \
    --save_iterations 7000 30000
```

**Key Points**:
- ✅ **KHÔNG dùng `--eval` flag** → Train trên cả train+test views (giống papers)
- ✅ **Path không cần chứa "360"** → Code tự detect NeRF Synthetic format
- ✅ **Sau training**: Render test views riêng và tính metrics (giống papers)
- ✅ **Test views được load từ `transforms_test.json`** khi render → Fixed split

### Detection Logic

Code tự động detect NeRF Synthetic nếu:
- Path chứa `transforms_train.json` và `transforms_test.json`
- Không có COLMAP structure (`sparse/` folder)

---

## Training với Mip-NeRF 360

### Command Format

```bash
python train.py \
    -s datasets/360_bicycle \
    -m output/bicycle_qualitative \
    --iterations 30000 \
    --eval \
    --test_iterations 7000 30000
```

**Key Points**:
- ⚠️ **Cần `--eval` flag** → Để enable LLFF hold split
- ⚠️ **Path phải chứa "360"** → Hoặc có `test.txt` file
- ⚠️ **Split không fixed** → Mỗi lần có thể khác nhau

---

## Recommended Workflow cho Paper

### Phase 1: Benchmark Metrics (NeRF Synthetic)

**Mục đích**: Quantitative comparison với papers

1. **Train trên NeRF Synthetic scenes**:
   - lego, chair, drums (3 scenes minimum)
   - Full training (30k iterations)
   - **KHÔNG có `--eval` flag** (train trên cả train+test)

2. **Render và Collect metrics**:
   - Render test views riêng sau training
   - Tính PSNR, SSIM, LPIPS trên test set
   - Compare với 3DGS paper numbers

3. **Report trong paper**:
   - Table với NeRF Synthetic results
   - So sánh với baseline và other methods

### Phase 2: Qualitative Results (Mip-NeRF 360)

**Mục đích**: Show visual quality

1. **Train trên Mip-NeRF 360 scenes**:
   - bicycle, bonsai, garden (2-3 scenes)
   - Full training (30k iterations)
   - With `--eval` flag

2. **Visual comparison**:
   - Render comparison images
   - Show quality preservation
   - Include trong supplementary materials

---

## Updated Experiment Strategy

### For Paper Benchmark (Recommended)

**Dataset**: NeRF Synthetic
- **Scenes**: lego, chair, drums (3 scenes)
- **Iterations**: 30k (full training)
- **Metrics**: PSNR, SSIM, LPIPS (comparable với papers)

**Experiments**:
1. Baseline (vanilla 3DGS)
2. ADP Config A (moderate)
3. ADP Config B (aggressive)
4. ADP Config C (balanced)

**Output**: Table comparable với 3DGS paper

### For Qualitative Evaluation (Optional)

**Dataset**: Mip-NeRF 360
- **Scenes**: bicycle, bonsai (2 scenes)
- **Iterations**: 30k
- **Purpose**: Visual quality, real-world robustness

**Output**: Comparison images, visual results

---

## Migration từ Mip-NeRF 360 sang NeRF Synthetic

### Current Status

Bạn đã train baseline trên **bicycle** (Mip-NeRF 360):
- PSNR: 26.25 dB
- SSIM: 0.8145
- LPIPS: 0.1882

**⚠️ Lưu ý**: Metrics này **KHÔNG comparable** với 3DGS paper vì:
- Different dataset (Mip-NeRF 360 vs NeRF Synthetic)
- Different split (LLFF hold vs fixed split)
- Different scenes

### Next Steps

1. **Download NeRF Synthetic dataset**
2. **Train baseline trên NeRF Synthetic** (lego scene)
3. **Train ADP experiments trên NeRF Synthetic**
4. **Compare với 3DGS paper numbers**

### Expected NeRF Synthetic Metrics (from 3DGS paper)

| Scene | PSNR | SSIM | LPIPS |
|-------|------|------|-------|
| lego | ~32.5 | ~0.96 | ~0.05 |
| chair | ~33.0 | ~0.97 | ~0.04 |
| drums | ~25.0 | ~0.92 | ~0.08 |

**Note**: NeRF Synthetic metrics thường **cao hơn** Mip-NeRF 360 vì:
- Synthetic data (cleaner)
- More training views (100 vs ~150)
- Less complex geometry

---

## Colab Cells Update

Các cells trong `COLAB_ADP_EXPERIMENTS.md` sẽ được update để:
- ✅ Support cả NeRF Synthetic và Mip-NeRF 360
- ✅ Auto-detect dataset type
- ✅ Use appropriate flags và settings

---

## References

- **NeRF Synthetic**: Original NeRF paper dataset
- **3DGS Paper**: Reports results trên cả NeRF Synthetic và Mip-NeRF 360
- **Mip-NeRF 360**: Real-world benchmark dataset

---

**Recommendation**: Dùng **NeRF Synthetic** cho paper benchmark metrics, **Mip-NeRF 360** cho qualitative results.

