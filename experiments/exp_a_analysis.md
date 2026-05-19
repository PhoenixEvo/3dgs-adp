# Experiment A Analysis - Still Not Pruning Enough

## Results (t=0.02, Pure Density)

### Comparison với Baseline

| Metric | Baseline | Exp A (t=0.02) | Change | Target | Status |
|--------|----------|----------------|--------|--------|--------|
| **Gaussians** | 2,878,617 | 2,972,562 | +93,945 (+3.3%) | -15 to -30% | FAILED |
| **Model Size** | 680.83 MB | 703.05 MB | +22.22 MB (+3.3%) | -15 to -30% | FAILED |
| **PSNR** | 26.249 dB | 25.920 dB | -0.329 dB | Drop < 0.3 dB | MARGINAL |
| **SSIM** | 0.8152 | 0.8086 | -0.0066 | Drop < 0.01 | OK |
| **LPIPS** | 0.1867 | 0.1932 | +0.0065 | Increase < 0.01 | OK |

## Problem Identified

**Gaussian count INCREASED instead of decreased!**

This means:
1. ADP is still not pruning enough (or at all)
2. Densification is happening normally
3. Net result: More Gaussians than baseline

## Possible Root Causes

### 1. Threshold Still Too High

Threshold = 0.02 means only top 2% densest Gaussians are pruned.

With normalized density [0, 1]:
- 0.02 might still be capturing too few Gaussians
- Need to check logs: How many Gaussians have `density > 0.02`?

### 2. Log Verification Needed

**CRITICAL**: Need to check training logs for:
```
[ADP] Config: k=20, density_th=0.02, bandwidth=adaptive, combine_opacity=False
```

If it shows `combine_opacity=True` or `density_th=0.1`, fix didn't apply!

### 3. Pruning Frequency

ADP prunes every 100 iterations (from iteration 500 onwards).

Expected total prunes: (7000 - 500) / 100 = 65 pruning events

If pruning only ~1000-2000 Gaussians per event with threshold 0.02, total pruned = 65K-130K.
But densification adds MORE than that → net increase!

## Recommended Actions

### Immediate Action: Check Logs

From training logs, verify:
1. Config printed at start (should show `combine_opacity=False`, `density_th=0.02`)
2. ADP log messages during training:
   ```
   ADP: X/Y Gaussians to prune (density>0.02)
   ```
   - What is X? (should be >> 0)
   - What is X/Y percentage?

### If Config is Correct: Lower Threshold Dramatically

Current threshold progression was too conservative:
- 0.01, 0.02, 0.03, 0.05 (all too high!)

**New strategy**: Use much lower thresholds

| Threshold | Expected % Pruned | Rationale |
|-----------|-------------------|-----------|
| **0.001** | Top 0.1% | Ultra conservative |
| **0.005** | Top 0.5% | Very conservative |
| **0.01** | Top 1% | Conservative (original plan) |
| **0.015** | Top 1.5% | New middle ground |

OR: Switch to **percentile-based thresholding**

### Alternative: Percentile-Based Pruning

Instead of absolute threshold, prune top N%:

```python
# In density_pruning.py
percentile_threshold = 95  # Prune top 5%
threshold_value = torch.quantile(density_normalized, percentile_threshold / 100)
prune_mask = density_normalized > threshold_value
```

This guarantees pruning X% of Gaussians each time.

## Experiments B, C, D OOM Issue

**Problem**: Too many Gaussians at end → OOM when saving

**Why**: Same reason as Exp A - not pruning enough

**Solutions**:
1. Fix threshold first
2. Or reduce resolution: `--resolution 4` instead of `--resolution 8`
3. Or reduce iterations: test with 5000 first

## Next Steps

### Step 1: Verify Exp A Config (URGENT)

Check training log for:
- Config printed at start
- ADP pruning messages
- Share 5-10 lines of ADP logs

### Step 2: Choose New Strategy

**Option A**: Lower absolute thresholds
- Test 0.001, 0.005, 0.01

**Option B**: Percentile-based
- Modify code to use percentiles
- Test 90th, 95th, 98th percentile

**Option C**: Hybrid approach
- Prune top N% of Gaussians
- But only if they meet minimum density threshold

### Step 3: Quick Test

Run one quick experiment (5000 iterations, resolution 4) with:
- Either threshold=0.005
- Or percentile=95 (top 5%)

Verify Gaussian count DECREASES before running full experiments.

## Expected Behavior (If Fixed)

With proper pruning:
- Gaussians should be 15-30% LESS than baseline (2.0M-2.4M)
- Not 3% MORE!

Example with threshold=0.005:
```
Iteration 1000: 100k Gaussians
Iteration 2000: 500k Gaussians
Iteration 3000: 1.5M Gaussians
Iteration 4000: 2.2M Gaussians (densification slowing)
Iteration 5000: 2.4M Gaussians (pruning > densification)
Iteration 7000: 2.3M Gaussians (stable or decreasing)
```

Current behavior (WRONG):
```
Iteration 7000: 2.97M Gaussians (more than baseline 2.88M!)
```

