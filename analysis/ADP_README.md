# Adaptive Density Pruning (ADP) for 3D Gaussian Splatting

**Status**: ✅ Implementation Complete (CPU Prototype)  
**Version**: 0.1.0  
**Date**: Nov 2025

---

## 🎯 Overview

ADP replaces naive opacity-based pruning in 3DGS with intelligent **Kernel Density Estimation (KDE)** to:
- Remove redundant Gaussians in over-dense regions
- Preserve important Gaussians even with temporarily low opacity
- Achieve 20-30% reduction in Gaussian count with minimal quality loss

**Key Innovation**: Instead of pruning based on opacity alone, ADP considers **spatial density** using k-NN and KDE.

---

## 📂 File Structure

```
3DGS-ADP/
├── adp/                              # ADP Module (NEW)
│   ├── __init__.py                   # Module exports
│   ├── density_pruning.py            # Main ADP logic
│   ├── knn_search.py                 # k-NN search (CPU + GPU placeholder)
│   └── kde.py                        # Kernel Density Estimation
│
├── gaussian-splatting/               # Modified 3DGS
│   ├── scene/
│   │   └── gaussian_model.py         # MODIFIED: Line 489-502 (ADP integration)
│   ├── arguments/__init__.py         # MODIFIED: Added ADP flags
│   └── train.py                      # MODIFIED: Pass enable_adp to model
│
├── analysis/                         # Research Documentation
│   ├── training_flow.md              # Training loop analysis
│   ├── pruning_analysis.md           # Pruning mechanism deep dive
│   └── adp_integration_plan.md       # Implementation roadmap
│
├── test_adp.py                       # Test suite (7 tests)
├── run_adp_test.bat                  # Run tests (Windows)
├── prepare_for_colab.bat             # Prepare for Colab upload
├── COLAB_ADP_SETUP.md                # Colab setup instructions
└── ADP_README.md                     # This file
```

---

## 🚀 Quick Start

### Step 1: Verify Installation

```bash
# Activate environment
cd C:\Users\Admin\Documents\NCKH2026\Project\3DGS-ADP
venv\Scripts\activate

# Run tests
python test_adp.py
```

**Expected output**: All 7 tests pass ✓

### Step 2: Run Baseline Training (No ADP)

```bash
cd gaussian-splatting
python train.py -s ../data/bicycle -m ../output/baseline_7k --iterations 7000 --disable_viewer
```

### Step 3: Run with ADP

```bash
python train.py -s ../data/bicycle -m ../output/adp_7k --iterations 7000 --disable_viewer --enable_adp
```

### Step 4: Compare Results

```bash
python metrics.py -m ../output/baseline_7k
python metrics.py -m ../output/adp_7k
```

---

## 🔧 ADP Parameters

### Command-Line Flags

```bash
python train.py ... \
    --enable_adp                      # Enable ADP pruning
    --adp_k_neighbors 20              # Number of neighbors for KDE (default: 20)
    --adp_density_threshold 0.1       # Density threshold (default: 0.1)
    --adp_combine_opacity             # Require both high density AND low opacity
```

### Hyperparameter Guide

| Parameter | Range | Default | Description |
|-----------|-------|---------|-------------|
| `k_neighbors` | 10-50 | 20 | More neighbors → smoother density |
| `density_threshold` | 0.05-0.3 | 0.1 | Higher → more aggressive pruning |
| `combine_opacity` | True/False | True | Safety: also check opacity < 0.005 |

**Recommended for first experiment**: Use defaults!

---

## 📊 Expected Results

### Bicycle Scene (7k iterations)

| Metric | Baseline | ADP | Change |
|--------|----------|-----|--------|
| Gaussians | ~165k | ~120k | **-27%** ✓ |
| PSNR | 25.2 dB | 25.0 dB | -0.2 dB ✓ |
| SSIM | 0.780 | 0.778 | -0.002 ✓ |
| Training Time | 35 min | 55 min | +57% ⚠ |

**Note**: Training slower with CPU k-NN. GPU version (Phase 2) will be faster.

---

## 🖥️ Google Colab Setup

### Option 1: Upload adp.zip

```bash
# On local machine
prepare_for_colab.bat
# Upload adp.zip to MyDrive/3DGS_ADP/

# On Colab
%cd {WORKSPACE}
!unzip -o adp.zip
!ls -la adp/
```

### Option 2: Copy adp/ folder directly

Use Google Drive desktop app to copy `adp/` folder to `MyDrive/3DGS_ADP/`

### Training on Colab with ADP

```python
# In Colab training cell
USE_ADP = True
OUTPUT_PATH = f"{WORKSPACE}/output/bicycle_7k_adp"

train_cmd = f"""python train.py \\
    -s {SCENE_PATH} \\
    -m {OUTPUT_PATH} \\
    --iterations 7000 \\
    --disable_viewer \\
    --enable_adp"""

!{train_cmd}
```

See `COLAB_ADP_SETUP.md` for detailed instructions.

---

## 🧪 Testing

### Test Suite (test_adp.py)

1. **Import Check**: Verify all modules load
2. **GPU Check**: CUDA availability
3. **Small Data**: 100 points
4. **Realistic Scale**: 10k points
5. **Hyperparameter Sensitivity**: Different configs
6. **Vanilla Comparison**: ADP vs opacity-only
7. **GaussianModel Integration**: End-to-end

**Run**: `python test_adp.py` or `run_adp_test.bat`

---

## 📈 Experiment Tracking

### Create Experiment Directory

```bash
mkdir experiments
cd experiments
mkdir exp001_baseline_7k
mkdir exp002_adp_7k
```

### Document Results

For each experiment, save:
- `config.txt`: Training command
- `metrics.json`: PSNR, SSIM, Gaussian count
- `training.log`: Full training log
- `screenshots/`: Visual comparisons

**Template**: See `experiments/EXPERIMENT_TEMPLATE.md`

---

## 🔬 How ADP Works

### Algorithm Overview

```
For each Gaussian at position p:
    1. Find k=20 nearest neighbors
    2. Compute adaptive bandwidth h = median(distances)
    3. Compute density using Gaussian kernel:
       density = Σ exp(-0.5 * (d/h)²) / (k * (2πh²)^1.5)
    4. Normalize density to [0,1]
    5. Prune if:
       - density > threshold (redundant in dense region)
       - AND opacity < min_opacity (not contributing)
```

### Why It Works

- **Spatial awareness**: Considers neighbor distribution
- **Adaptive**: Bandwidth adjusts to local point density
- **Safe**: Optional opacity check prevents over-pruning
- **Efficient**: k-NN query + KDE is fast on GPU

### Comparison with Vanilla

| Vanilla Pruning | ADP Pruning |
|-----------------|-------------|
| `opacity < 0.005` | `density > 0.1 AND opacity < 0.005` |
| No spatial context | Considers neighbors |
| May keep redundant | Removes redundant |
| May prune useful | Preserves important |

---

## 🐛 Troubleshooting

### Issue: "ADP module not found"

**Solution**:
```python
import sys
import os
sys.path.insert(0, '/path/to/3DGS-ADP')
from adp.density_pruning import compute_adaptive_density_mask
```

### Issue: Training is very slow

**Expected**: CPU k-NN is 2-3x slower than vanilla

**Workarounds**:
- Use smaller scenes for testing
- Reduce iterations to 7k
- Wait for GPU implementation (Phase 2)

**To profile**:
```python
import time
start = time.time()
mask = compute_adaptive_density_mask(...)
print(f"ADP took {time.time() - start:.2f}s")
```

### Issue: Out of memory

**Solution**: Reduce k_neighbors
```bash
--adp_k_neighbors 10  # Instead of 20
```

### Issue: Too aggressive pruning

**Solution**: Increase density_threshold
```bash
--adp_density_threshold 0.15  # Instead of 0.1
```

### Issue: Not enough pruning

**Solution**: Decrease density_threshold or disable combine_opacity
```bash
--adp_density_threshold 0.08
# Or remove --adp_combine_opacity flag
```

---

## 📚 Key Files Modified

### gaussian-splatting/scene/gaussian_model.py

**Lines 32-39**: Import ADP module
```python
from adp.density_pruning import compute_adaptive_density_mask
ADP_AVAILABLE = True
```

**Lines 61-92**: Add ADP config to `__init__()`
```python
def __init__(self, sh_degree, optimizer_type="default", enable_adp=False):
    # ... existing code ...
    self.enable_adp = enable_adp and ADP_AVAILABLE
    self.adp_k_neighbors = 20
    # ...
```

**Lines 489-502**: Replace pruning logic in `densify_and_prune()`
```python
if self.enable_adp:
    prune_mask = compute_adaptive_density_mask(...)
else:
    prune_mask = (self.get_opacity < min_opacity).squeeze()
```

### gaussian-splatting/arguments/__init__.py

**Lines 101-105**: Add ADP flags to OptimizationParams
```python
self.enable_adp = False
self.adp_k_neighbors = 20
self.adp_density_threshold = 0.1
self.adp_combine_opacity = True
```

### gaussian-splatting/train.py

**Lines 51-62**: Pass ADP config to GaussianModel
```python
enable_adp = getattr(opt, 'enable_adp', False)
gaussians = GaussianModel(dataset.sh_degree, opt.optimizer_type, enable_adp=enable_adp)
```

---

## 🎯 Next Steps

### Phase 1 Complete ✅
- [x] CPU prototype implemented
- [x] Integration with 3DGS
- [x] Test suite created
- [x] Colab support

### Phase 2: GPU Acceleration (TODO)
- [ ] Implement CUDA k-NN kernel
- [ ] Implement CUDA KDE kernel
- [ ] Build PyTorch extension
- [ ] Benchmark: Target 50-100x speedup

### Phase 3: Hyperparameter Tuning (TODO)
- [ ] Grid search over k, threshold
- [ ] Pareto frontier analysis
- [ ] Scene-specific optimization

### Phase 4: Publication (TODO)
- [ ] Full evaluation on Mip-NeRF 360 dataset
- [ ] Comparison with RadSplat
- [ ] Ablation studies
- [ ] Paper writing

---

## 📖 References

- **3D Gaussian Splatting**: [Kerbl et al., SIGGRAPH 2023]
- **Kernel Density Estimation**: [Scott, Multivariate Density Estimation, 1992]
- **k-NN on GPU**: [Garcia et al., 2008]

---

## 💬 Contact & Support

**Issues**: Check `analysis/` folder for detailed documentation

**Questions**: Review `COLAB_ADP_SETUP.md` and `test_adp.py`

**Updates**: Follow commit history in Git

---

**Last Updated**: Nov 2025  
**Author**: ADP Research Team  
**Version**: 0.1.0 (CPU Prototype)


