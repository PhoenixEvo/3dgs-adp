# Experiment Template

Copy this template for each experiment.

---

## Experiment Info

**ID**: exp001_baseline_7k  
**Date**: 2025-11-05  
**Purpose**: Baseline 3DGS performance on bicycle scene  
**Status**: ✅ Completed / ⏳ Running / ❌ Failed

---

## Configuration

### Dataset
- **Scene**: bicycle
- **Path**: `/content/drive/MyDrive/datasets/bicycle`
- **Images**: 194
- **Resolution**: Downscaled 2x

### Training Parameters
```bash
python train.py \
    -s /path/to/scene \
    -m /path/to/output \
    --iterations 7000 \
    --test_iterations 3500 7000 \
    --save_iterations 3500 7000 \
    --checkpoint_iterations 5000 \
    --disable_viewer \
    --resolution 2
```

### ADP Parameters (if applicable)
- **Enabled**: Yes / No
- **k_neighbors**: 20
- **density_threshold**: 0.1
- **combine_opacity**: True
- **bandwidth**: adaptive

### Hardware
- **Device**: RTX 4050 6GB / T4 16GB / V100 32GB
- **Training Time**: ~35 minutes

---

## Results

### Quantitative Metrics

| Metric | Value | Target | Pass/Fail |
|--------|-------|--------|-----------|
| **Gaussian Count** | 165,432 | - | - |
| **PSNR** | 25.2 dB | >24 dB | ✅ |
| **SSIM** | 0.780 | >0.75 | ✅ |
| **LPIPS** | 0.152 | <0.20 | ✅ |
| **Training Time** | 35 min | <60 min | ✅ |
| **Final Loss** | 0.052 | <0.10 | ✅ |

### Gaussian Evolution

| Iteration | Count | Notes |
|-----------|-------|-------|
| 0 | 54,275 | Initial SfM |
| 500 | 54,275 | Densification starts |
| 3,500 | 175,000 | Peak growth |
| 7,000 | 165,432 | Final |

### Pruning Statistics (ADP only)

| Iteration | Candidates (Density) | Candidates (Opacity) | Pruned | Kept |
|-----------|----------------------|----------------------|--------|------|
| 600 | 12,500 | 8,200 | 6,100 | 64,175 |
| 1,200 | 18,300 | 11,400 | 9,800 | 85,500 |
| ... | ... | ... | ... | ... |

---

## Qualitative Assessment

### Visual Quality
- **Rendering artifacts**: None / Minor / Major
- **View synthesis**: Smooth / Acceptable / Poor
- **Detail preservation**: Excellent / Good / Poor

### Observations
- Training converged smoothly
- No obvious over/under-fitting
- Comparable to published results

---

## Comparison (if applicable)

### vs Baseline

| Metric | Baseline | This Exp | Δ | % Change |
|--------|----------|----------|---|----------|
| Gaussians | 165,432 | 120,500 | -44,932 | **-27%** |
| PSNR | 25.2 | 25.0 | -0.2 | -0.8% |
| SSIM | 0.780 | 0.778 | -0.002 | -0.3% |
| Training Time | 35 min | 55 min | +20 min | +57% |

---

## Files

### Saved Outputs
- `point_cloud/iteration_7000/point_cloud.ply` - Final model
- `train/` - Rendered training views
- `test/` - Rendered test views  
- `cfg_args` - Configuration file
- `cameras.json` - Camera parameters

### Logs
- `training.log` - Full training log
- `metrics.json` - Computed metrics
- `densification_stats.txt` - Gaussian count evolution

### Screenshots
- `comparison_view1.png` - Side-by-side comparison
- `comparison_view2.png` - Another view
- `density_heatmap.png` - Gaussian density visualization (ADP)

---

## Issues / Notes

### Problems Encountered
- None / List issues here

### Hyperparameter Tuning
- Initial `density_threshold=0.15` was too conservative
- Reduced to `0.1` for better pruning

### Future Improvements
- Try k_neighbors=30 for smoother density
- Test on larger scene (garden)

---

## Code Changes (if any)

```python
# Modified training command
# Changed: ...
# Reason: ...
```

---

## Reproducibility

### Exact Command
```bash
cd C:\Users\Admin\Documents\NCKH2026\Project\3DGS-ADP\gaussian-splatting

python train.py \
    -s C:\Users\Admin\Documents\NCKH2026\Project\data\bicycle \
    -m C:\Users\Admin\Documents\NCKH2026\Project\output\exp001 \
    --iterations 7000 \
    --test_iterations 3500 7000 \
    --save_iterations 3500 7000 \
    --checkpoint_iterations 5000 \
    --disable_viewer \
    --resolution 2

python render.py -m ../output/exp001 --iteration 7000
python metrics.py -m ../output/exp001
```

### Environment
- **OS**: Windows 11 / Linux
- **CUDA**: 12.1
- **PyTorch**: 2.1.0
- **Python**: 3.11
- **Commit**: `abc123def`

---

## Sign-off

**Completed by**: [Your Name]  
**Date**: 2025-11-05  
**Reviewed**: Yes / No  
**Publication Ready**: Yes / No

---

## Appendix

### Full Training Log (snippet)
```
[ITER 1000] Loss: 0.0825, PSNR: 23.5
[ITER 2000] Loss: 0.0712, PSNR: 24.2
...
```

### Hyperparameter Search (if applicable)
| k | threshold | Gaussians | PSNR | Winner |
|---|-----------|-----------|------|--------|
| 10 | 0.1 | 135k | 24.8 | |
| 20 | 0.1 | 120k | 25.0 | ✓ |
| 30 | 0.1 | 118k | 24.9 | |


