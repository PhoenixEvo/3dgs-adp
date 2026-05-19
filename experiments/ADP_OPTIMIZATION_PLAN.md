# Kế hoạch Tối ưu ADP cho Paper

## Mục tiêu

Tìm **optimal hyperparameters** cho ADP để đạt được:
- ✅ **Giảm số lượng Gaussians** (efficiency)
- ✅ **Giữ quality** (PSNR/SSIM/LPIPS)
- ✅ **Tăng training speed** (ít Gaussians hơn = nhanh hơn)
- ✅ **Robust** trên nhiều scenes

---

## 1. Phân tích Vấn đề Hiện Tại

### Current Status (Exp3 Aggressive):

```
Settings:
- density_threshold = 0.05
- combine_opacity = True (AND logic)
- k_neighbors = 20

Results:
- Pruned: 8/1.5M Gaussians (0.0005%)
- density>0.05: 222 (0.014%)
- opacity<0.005: 153,939 (10%)
```

### Root Cause Analysis:

1. **AND Logic quá strict**: 
   - High density areas → High opacity (important features)
   - Low opacity areas → Low density (background)
   - Overlap = rất nhỏ

2. **Threshold quá cao**:
   - 0.05 chỉ capture top 0.014% densest regions
   - Cần percentile-based hoặc lower threshold

3. **Normalization bias**:
   - Min-max normalization phụ thuộc vào distribution
   - Có thể dùng percentile thay vì absolute

---

## 2. Experimental Design

### 2.1 Hyperparameter Space

#### **A. Density Threshold Strategy**

| Strategy | Values | Rationale |
|---------|--------|-----------|
| **Absolute** | [0.01, 0.02, 0.03, 0.05, 0.08, 0.1] | Direct control |
| **Percentile** | [85th, 90th, 95th, 98th, 99th] | Scene-agnostic |
| **Adaptive** | Auto-tune based on density distribution | Optimal |

**Recommendation**: Test cả 3 strategies, chọn best.

#### **B. Opacity Combination**

| Method | Logic | Expected Pruned | Use Case |
|--------|-------|----------------|----------|
| **AND** | `(density > T) AND (opacity < 0.005)` | 0.01-0.1% | Conservative, safe |
| **OR** | `(density > T) OR (opacity < 0.005)` | 5-15% | Aggressive, like vanilla |
| **Weighted** | `w1*density + w2*(1-opacity) > T` | 1-10% | Flexible, tunable |
| **Pure Density** | `density > T` only | 0.5-5% | Focus on redundancy |

**Recommendation**: Start với **Weighted** để có flexibility.

#### **C. k-Neighbors**

| k | Pros | Cons | Use Case |
|---|------|------|----------|
| **10** | Fast, local | Noisy estimates | Quick tests |
| **20** | Balanced | Current default | General purpose |
| **30** | Smooth | Miss local details | Large scenes |
| **50** | Very smooth | Over-smoothed | Very dense scenes |

**Recommendation**: Test [15, 20, 30] first.

#### **D. Bandwidth Method**

| Method | Description | Expected Best |
|--------|-------------|---------------|
| **Adaptive** | Median distance to k-NN | ✅ Best (current) |
| **Fixed** | Constant bandwidth | Scene-dependent |
| **Scott's Rule** | n^(-1/(d+4)) | Theoretical optimal |

**Recommendation**: Keep **adaptive** (already optimal).

---

## 3. Experiment Phases

### **Phase 1: Quick Screening (1-2 days)**

**Goal**: Identify promising parameter ranges

**Scenes**: `bicycle` only (fast iteration)

**Iterations**: 7000 (quick test)

**Grid Search**:

```python
# Quick screening grid
configs = [
    # Strategy 1: Lower absolute thresholds
    {'threshold': 0.01, 'combine': 'AND', 'k': 20},
    {'threshold': 0.02, 'combine': 'AND', 'k': 20},
    {'threshold': 0.03, 'combine': 'AND', 'k': 20},
    
    # Strategy 2: Percentile-based
    {'threshold': '90th', 'combine': 'AND', 'k': 20},
    {'threshold': '95th', 'combine': 'AND', 'k': 20},
    
    # Strategy 3: Pure density (no opacity check)
    {'threshold': 0.05, 'combine': 'NONE', 'k': 20},
    {'threshold': 0.08, 'combine': 'NONE', 'k': 20},
    
    # Strategy 4: Different k values
    {'threshold': 0.03, 'combine': 'AND', 'k': 15},
    {'threshold': 0.03, 'combine': 'AND', 'k': 30},
]
```

**Metrics to Track**:
- Number of Gaussians pruned per iteration
- Final Gaussian count
- PSNR, SSIM, LPIPS
- Training time

**Success Criteria**:
- Prune > 0.1% Gaussians consistently
- PSNR drop < 0.3 dB
- SSIM drop < 0.01

---

### **Phase 2: Focused Tuning (3-5 days)**

**Goal**: Fine-tune best candidates from Phase 1

**Scenes**: `bicycle`, `bonsai` (2 scenes for robustness)

**Iterations**: 7000-15000 (depending on Colab time)

**Focus Areas**:

1. **Best threshold range** (from Phase 1)
   - Test 5-10 values around best candidate
   - Example: If 0.03 was best, test [0.025, 0.027, 0.03, 0.033, 0.035]

2. **Weighted combination** (if promising)
   - Test weight ratios: w1/w2 = [0.5, 1.0, 2.0, 5.0]
   - Example: `score = 0.5*density + 0.5*(1-opacity)`

3. **Percentile vs Absolute**
   - Compare best percentile vs best absolute
   - Choose more robust one

**Metrics**:
- Detailed per-iteration pruning stats
- Quality metrics at multiple checkpoints (3.5k, 7k, 15k)
- Memory usage
- Rendering speed

---

### **Phase 3: Full Evaluation (1 week)**

**Goal**: Validate on multiple scenes, prepare paper results

**Scenes**: `bicycle`, `bonsai`, `garden` (if memory allows), `room`

**Iterations**: 30000 (full training)

**Configurations**:

1. **Baseline** (vanilla 3DGS)
2. **ADP Best** (from Phase 2)
3. **ADP Aggressive** (more pruning, lower quality)
4. **ADP Conservative** (less pruning, higher quality)

**Comprehensive Metrics**:

| Metric | Description | Target |
|--------|-------------|--------|
| **Gaussian Reduction** | % fewer Gaussians vs baseline | 10-30% |
| **PSNR** | Peak Signal-to-Noise Ratio | > baseline - 0.2 dB |
| **SSIM** | Structural Similarity | > baseline - 0.01 |
| **LPIPS** | Learned Perceptual Image Patch Similarity | < baseline + 0.01 |
| **Training Time** | Total training time | < baseline + 20% |
| **Rendering FPS** | Frames per second | > baseline (fewer Gaussians) |
| **Memory Usage** | Peak VRAM | < baseline |

**Analysis**:
- Statistical significance tests
- Per-scene breakdown
- Failure cases (if any)
- Ablation studies

---

## 4. Implementation Strategy

### 4.1 Modified Pruning Logic (Proposed)

**Current** (too strict):
```python
prune = (density > threshold) AND (opacity < 0.005)
```

**Option 1: Weighted Score**
```python
# Normalize both to [0, 1]
density_norm = (density - min) / (max - min)
opacity_norm = opacity / max_opacity  # or use 1 - opacity for "low opacity score"

# Weighted combination
score = w1 * density_norm + w2 * (1 - opacity_norm)
prune = score > threshold
```

**Option 2: Percentile Threshold**
```python
# Use percentile instead of absolute
threshold_value = torch.quantile(density_normalized, percentile)
prune = density_normalized > threshold_value
```

**Option 3: Two-Stage Pruning**
```python
# Stage 1: Pure density pruning (aggressive)
density_prune = density_normalized > threshold_low

# Stage 2: Density + opacity (conservative)
combined_prune = (density_normalized > threshold_high) AND (opacity < 0.005)

# Final: Union of both
prune = density_prune OR combined_prune
```

**Option 4: Adaptive Threshold**
```python
# Threshold adapts to density distribution
mean_density = density_normalized.mean()
std_density = density_normalized.std()
threshold = mean_density + alpha * std_density  # alpha = 1.0, 1.5, 2.0
prune = density_normalized > threshold
```

---

## 5. Metrics và Analysis Framework

### 5.1 Key Metrics

#### **Efficiency Metrics**:

```python
# Gaussian reduction
reduction_pct = (baseline_count - adp_count) / baseline_count * 100

# Training speedup
speedup = baseline_time / adp_time

# Memory reduction
memory_reduction = (baseline_vram - adp_vram) / baseline_vram * 100
```

#### **Quality Metrics**:

```python
# PSNR drop (should be small)
psnr_drop = baseline_psnr - adp_psnr

# SSIM drop (should be small)
ssim_drop = baseline_ssim - adp_ssim

# LPIPS increase (should be small)
lpips_increase = adp_lpips - baseline_lpips
```

#### **Pruning Statistics**:

```python
# Per-iteration stats
pruned_per_iter = []
density_candidates_per_iter = []
opacity_candidates_per_iter = []

# Final stats
total_pruned = sum(pruned_per_iter)
avg_pruned_per_iter = total_pruned / num_densification_steps
```

---

### 5.2 Visualization

**For Paper**:

1. **Pruning Curve**: 
   - X: Iteration
   - Y: Cumulative Gaussians pruned
   - Compare: Baseline vs ADP

2. **Quality vs Efficiency Trade-off**:
   - X: Gaussian reduction (%)
   - Y: PSNR (dB)
   - Scatter plot: Different configs

3. **Per-Scene Results Table**:
   - Rows: Scenes
   - Cols: Metrics (Gaussians, PSNR, SSIM, LPIPS, Time)

4. **Ablation Study**:
   - Table: Effect of each hyperparameter
   - Best config highlighted

---

## 6. Recommended Experiment Sequence

### **Week 1: Quick Screening**

**Day 1-2**: Test absolute thresholds [0.01, 0.02, 0.03, 0.05]
- Scene: bicycle
- Iterations: 7000
- Focus: Find threshold that prunes 0.5-2% consistently

**Day 3-4**: Test percentile thresholds [85th, 90th, 95th]
- Scene: bicycle
- Iterations: 7000
- Focus: Compare with best absolute

**Day 5**: Test pure density (no opacity check)
- Scene: bicycle
- Iterations: 7000
- Focus: See maximum pruning potential

**Day 6-7**: Test different k values [15, 20, 30]
- Scene: bicycle
- Iterations: 7000
- Focus: Find optimal k for density estimation

**Output**: Top 3-5 candidate configs

---

### **Week 2: Focused Tuning**

**Day 1-2**: Fine-tune threshold around best candidate
- Scenes: bicycle, bonsai
- Iterations: 7000
- Test: ±0.005 around best threshold

**Day 3-4**: Test weighted combination
- Scenes: bicycle, bonsai
- Iterations: 7000
- Test: Weight ratios [0.3, 0.5, 0.7, 1.0]

**Day 5-7**: Compare best configs side-by-side
- Scenes: bicycle, bonsai
- Iterations: 15000
- Full metrics comparison

**Output**: Best configuration for paper

---

### **Week 3: Full Evaluation**

**Day 1-3**: Train best config on all scenes
- Scenes: bicycle, bonsai, garden, room
- Iterations: 30000
- Full metrics

**Day 4-5**: Ablation studies
- Test: Remove each component (k-NN, KDE, density threshold)
- Show: Contribution of each part

**Day 6-7**: Paper results preparation
- Tables, figures, statistical analysis
- Write results section

---

## 7. Expected Results (Targets)

### **Best Case Scenario**:

| Metric | Baseline | ADP Best | Improvement |
|--------|----------|----------|-------------|
| **Gaussians** | 2.0M | 1.5M | -25% |
| **PSNR** | 25.2 dB | 25.0 dB | -0.2 dB |
| **SSIM** | 0.780 | 0.778 | -0.002 |
| **LPIPS** | 0.120 | 0.122 | +0.002 |
| **Training Time** | 35 min | 40 min | +14% |
| **Rendering FPS** | 60 | 75 | +25% |

### **Acceptable Range**:

- Gaussian reduction: **10-30%**
- PSNR drop: **< 0.3 dB**
- SSIM drop: **< 0.01**
- LPIPS increase: **< 0.01**
- Training overhead: **< 20%**

---

## 8. Paper-Worthy Findings

### **Key Contributions** (for paper):

1. **Adaptive Density Pruning**: Novel pruning strategy using KDE
2. **Selective Pruning**: More accurate than opacity-only (prunes truly redundant Gaussians)
3. **Quality Preservation**: Maintains rendering quality while reducing model size
4. **Efficiency Gain**: Faster rendering due to fewer Gaussians

### **Ablation Studies** (for paper):

1. **Effect of k-NN**: Show how k affects density estimation
2. **Effect of Threshold**: Show quality vs efficiency trade-off
3. **Effect of Opacity Combination**: AND vs OR vs Weighted
4. **Effect of Bandwidth**: Adaptive vs Fixed

### **Comparison** (for paper):

1. **vs Vanilla 3DGS**: Baseline comparison
2. **vs Other Pruning Methods**: If available (RadSplat, etc.)
3. **Per-Scene Analysis**: Show robustness

---

## 9. Next Steps (Immediate Actions)

### **Action 1: Implement Weighted Combination** (if not exists)

Add to `density_pruning.py`:
```python
def compute_weighted_pruning_mask(
    positions, opacities,
    density_weight=0.5,
    opacity_weight=0.5,
    threshold=0.5,
    ...
):
    # Compute density and opacity scores
    density_score = normalize_density(density)
    opacity_score = 1 - normalize_opacity(opacities)  # Low opacity = high score
    
    # Weighted combination
    combined_score = density_weight * density_score + opacity_weight * opacity_score
    
    # Prune if score > threshold
    prune_mask = combined_score > threshold
    return prune_mask
```

### **Action 2: Implement Percentile Threshold**

Add to `density_pruning.py`:
```python
def compute_percentile_threshold(density_normalized, percentile=90):
    threshold_value = torch.quantile(density_normalized, percentile / 100.0)
    return threshold_value
```

### **Action 3: Create Experiment Script**

Create `experiments/run_hyperparameter_search.py`:
- Grid search over parameter space
- Automatic metrics collection
- Results export to CSV/JSON

### **Action 4: Update Colab Notebook**

Add experiment cells:
- Cell for hyperparameter configuration
- Cell for running multiple experiments
- Cell for comparing results

---

## 10. Success Criteria

### **For Paper Publication**:

- [ ] **Statistical Significance**: ADP shows consistent improvement
- [ ] **Multiple Scenes**: Validated on 3+ scenes
- [ ] **Quality Preservation**: PSNR drop < 0.3 dB
- [ ] **Efficiency Gain**: 10-30% Gaussian reduction
- [ ] **Ablation Studies**: Show contribution of each component
- [ ] **Reproducibility**: Code and configs documented

### **For Research Contribution**:

- [ ] **Novel Method**: KDE-based pruning is new
- [ ] **Better than Baseline**: Selective pruning > opacity-only
- [ ] **Practical Impact**: Faster rendering, smaller models
- [ ] **Theoretical Foundation**: KDE theory supports approach

---

## Appendix: Quick Reference

### **Recommended Starting Configs**:

```python
# Config 1: Conservative (safe, less pruning)
{
    'threshold': 0.05,
    'combine': 'AND',
    'k': 20
}

# Config 2: Moderate (balanced)
{
    'threshold': 0.03,
    'combine': 'AND',
    'k': 20
}

# Config 3: Aggressive (more pruning)
{
    'threshold': 0.02,
    'combine': 'OR',
    'k': 20
}

# Config 4: Pure Density (maximum pruning)
{
    'threshold': 0.05,
    'combine': 'NONE',
    'k': 20
}

# Config 5: Percentile-based (scene-agnostic)
{
    'threshold': '90th',
    'combine': 'AND',
    'k': 20
}
```

### **Monitoring Commands**:

```bash
# Check pruning stats during training
grep "ADP:" training.log | tail -20

# Count final Gaussians
python -c "import plyfile; p=plyfile.PlyData.read('point_cloud.ply'); print(len(p['vertex']))"

# Compare metrics
python metrics.py -m baseline_output
python metrics.py -m adp_output
```

---

**Last Updated**: Based on Exp3 Aggressive results (8 Gaussians pruned)
**Next Review**: After Phase 1 screening results







