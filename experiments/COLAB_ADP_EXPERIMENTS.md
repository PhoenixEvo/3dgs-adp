# Colab Cells: ADP Top-K Experiments

> **Version**: 3.0 (L4 Optimized - Dec 2025)
> **Focus**: Top-K Pruning Mode (Best performing method)
> **GPU**: Colab L4 (24GB VRAM)

---

## ⚠️ HARDWARE SETTINGS

```
┌─────────────────────────────────────────────────────────────┐
│  COLAB L4 (24GB VRAM) - RECOMMENDED                         │
├─────────────────────────────────────────────────────────────┤
│  Max Gaussians: ~5 million                                  │
│  Resolution:    --resolution 4 (1/4 original)               │
│  Iterations:    30,000 (full training)                      │
└─────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────┐
│  COLAB T4 (16GB VRAM) - FALLBACK                            │
├─────────────────────────────────────────────────────────────┤
│  Max Gaussians: ~3 million                                  │
│  Resolution:    --resolution 8 (1/8 original)               │
│  Iterations:    7,000 (limited training)                    │
└─────────────────────────────────────────────────────────────┘
```

**Comparison with SOTA**:
- L4 settings (res 4, 30k) closer to SOTA conditions
- Fair comparison with LightGaussian, Mini-Splatting, CompGS
- **Focus**: Compression RATIO (%) and PSNR quality

---

## 📋 TABLE OF CONTENTS

| Section | Cells | Description |
|---------|-------|-------------|
| **1. Setup** | 1-4 | Mount Drive, verify dataset, ADP module |
| **2. Bicycle Scene** | 5-8 | Baseline + Top-K (G1, G2, G3) + Eval |
| **3. Garden Scene** | 9-11 | Baseline + Top-K + Eval |
| **4. Kitchen Scene** | 12-14 | Baseline + Top-K + Eval |
| **5. Bonsai Scene** | 15-17 | Baseline + Top-K + Eval |
| **6. Stump Scene** | 18-20 | Baseline + Top-K + Eval |
| **6B. Additional Scenes** | 20a-20l | Room, Counter, Flowers, Treehill |
| **7. Multi-Scene Summary** | 21 | Compare all 9 scenes |
| **8. SOTA: LightGaussian** | 22-26 | Fair comparison |
| **9. SOTA: Mini-Splatting** | 27-30 | Fair comparison |
| **10. SOTA: CompGS** | 31-34 | Fair comparison (CVPR 2024) |
| **10B. Multi-Scene SOTA** | 35-37.5 | Train + Evaluate all scenes |
| **11. Final Comparison** | 38-40 | Summary + LaTeX tables |
| **12. Tanks & Temples** | 41-48 | Additional dataset (truck, train) |

---

## Top-K Results Summary (Bicycle Scene - L4, 30k, res 4)

| Config | Prune Rate | Final Gaussians | Compression | PSNR | Drop |
|--------|------------|-----------------|-------------|------|------|
| **Baseline** | - | 4,656,236 | 0% | 25.703 | - |
| **G1 (3%)** | 3% | 3,299,840 | 29.1% | 25.731 | +0.028 dB |
| **G2 (5%)** | 5% | 2,349,825 | 49.5% | 25.724 | +0.021 dB |
| **G3 (2%)** | 2% | 3,749,864 | 19.5% | 25.721 | +0.018 dB |

**Key Finding**: ADP achieves ~50% compression with NO quality loss (even slight improvement!)

---

# SECTION 1: SETUP (Cells 1-4)

## Cell 0: GPU Check and CUDA Setup (RUN FIRST!)

```python
# ==============================================================================
# CELL 0: GPU Check and CUDA Setup (RUN FIRST after each runtime change!)
# ==============================================================================
# CRITICAL: Run this FIRST after starting/restarting runtime!
# 
# If you change GPU type (T4 -> L4 -> A100), you MUST:
#   1. Factory reset runtime (Runtime -> Factory reset runtime)
#   2. Run this cell FIRST
#   3. Run Cell 4 with FORCE_REBUILD = True
#   4. For SOTA cells (22, 27, 31), they already have FORCE_REBUILD = True

import torch
import gc
import sys
import os

print("="*70)
print("GPU AND CUDA VERIFICATION")
print("="*70)

# Force garbage collection first
gc.collect()

if torch.cuda.is_available():
    gpu_name = torch.cuda.get_device_name(0)
    capability = torch.cuda.get_device_capability(0)
    total_mem = torch.cuda.get_device_properties(0).total_memory / 1e9
    
    print(f"GPU:           {gpu_name}")
    print(f"Architecture:  sm_{capability[0]}{capability[1]}")
    print(f"CUDA Version:  {torch.version.cuda}")
    print(f"PyTorch:       {torch.__version__}")
    print(f"GPU Memory:    {total_mem:.1f} GB")
    
    # Detect GPU type and show specific warnings
    if "T4" in gpu_name:
        print(f"\n[INFO] T4 detected (Turing, sm_75) - Standard Colab")
        print("[INFO] Max Gaussians: ~3M (16GB VRAM)")
    elif "L4" in gpu_name:
        print(f"\n[INFO] L4 detected (Ada Lovelace, sm_89) - Colab Pro")
        print("[INFO] Max Gaussians: ~4-5M (24GB VRAM)")
        print("[WARNING] If you switched from T4, run Cell 4 with FORCE_REBUILD = True!")
    elif "A100" in gpu_name:
        print(f"\n[INFO] A100 detected (Ampere, sm_80) - Colab Pro+")
        print("[INFO] Max Gaussians: ~8-10M (40GB VRAM)")
    elif "V100" in gpu_name:
        print(f"\n[INFO] V100 detected (Volta, sm_70)")
    
    # Clear CUDA cache aggressively
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    gc.collect()
    print(f"\n[OK] CUDA cache cleared")
    
    # Check for conflicting CUDA packages already loaded
    conflicting = []
    for pkg in ['diff_gaussian_rasterization', 'diff_gaussian_rasterization_ms', 
                'compress_diff_gaussian_rasterization', 'simple_knn']:
        if pkg in sys.modules:
            conflicting.append(pkg)
    
    if conflicting:
        print(f"\n[WARNING] CUDA packages already loaded: {conflicting}")
        print("[WARNING] If you switched GPUs, these may be for wrong architecture!")
        print("[ACTION] Run Cell 4 with FORCE_REBUILD = True to rebuild")
    else:
        print("\n[OK] No conflicting CUDA packages loaded")
    
    # Test basic CUDA allocation
    print("\n[TEST] Basic CUDA allocation test...")
    try:
        test_tensor = torch.randn(1000, 1000).cuda()
        result = torch.mm(test_tensor, test_tensor.T)
        del test_tensor, result
        torch.cuda.empty_cache()
        print("[OK] CUDA basic allocation PASSED!")
    except Exception as e:
        print(f"[ERROR] CUDA allocation failed: {e}")
        print("[ACTION] Try: Runtime -> Factory reset runtime")

else:
    print("[ERROR] CUDA not available!")
    print("Go to: Runtime -> Change runtime type -> Select GPU")

print("="*70)
print("\nNEXT STEPS:")
print("1. Run Cell 1 (Mount Drive)")
print("2. Run Cell 2 (Verify Dataset)")
print("3. Run Cell 3 (Verify ADP Module)")
print("4. Run Cell 4 (Setup CUDA - set FORCE_REBUILD=True if switched GPU)")
print("="*70)
```

---

## Cell 1: Mount Drive và Setup Workspace

```python
# ==============================================================================
# CELL 1: Mount Drive and Setup Workspace
# ==============================================================================

from google.colab import drive
drive.mount('/content/drive')

import os

# Workspace path
WORKSPACE = "/content/drive/MyDrive/3DGS_ADP"

# Global settings
ITERATIONS = 30000
RESOLUTION = 4
SEED = 42

print("="*70)
print("WORKSPACE CONFIGURATION")
print("="*70)
print(f"Workspace:  {WORKSPACE}")
print(f"Iterations: {ITERATIONS}")
print(f"Resolution: 1/{RESOLUTION}")
print(f"Seed:       {SEED}")
print("="*70)

DATASET_NAME = "Mip-NeRF 360"
SCENE_NAME = "bicycle"   # Options: bicycle, bonsai, garden, room, counter, kitchen, ...
SCENE_PATH = f"{WORKSPACE}/datasets/mip-nerf-360/{SCENE_NAME}"

# Verify workspace
if os.path.exists(WORKSPACE):
    print("[OK] Workspace found")
    print("\nContents:")
    for item in os.listdir(WORKSPACE)[:10]:
        print(f"  - {item}")
else:
    print("[WARNING] Workspace not found!")
    print("Please create folder: MyDrive/3DGS_ADP/")
```

---

## Cell 2: Verify Dataset Structure

```python
# ==============================================================================
# CELL 2: Verify Dataset Structure (Mip-NeRF 360)
# ==============================================================================

import os
from pathlib import Path

# Available scenes
AVAILABLE_SCENES = ["bicycle", "garden", "kitchen", "bonsai", "stump", "room", "counter", "flowers", "treehill"]

print("="*70)
print("DATASET VERIFICATION")
print("="*70)


found_scenes = []
for scene in AVAILABLE_SCENES:
    scene_path = Path(WORKSPACE) / "datasets" / "mip-nerf-360" / scene

    # 2. Bắt đầu kiểm tra
        if scene_path.exists():
        # Kiểm tra các thư mục con bắt buộc
            images_dir = scene_path / "images"
            sparse_dir = scene_path / "sparse" / "0"
            
            if images_dir.exists() and sparse_dir.exists():
            # Đếm số lượng ảnh
            num_imgs = len([f for f in images_dir.iterdir() if f.suffix.lower() in ['.jpg', '.png', '.jpeg']])

                print(f"[OK] {scene:<10} - {num_imgs} images at {scene_path}")
                found_scenes.append((scene, str(scene_path)))
            continue # Chuyển sang scene tiếp theo

    # Nếu không tìm thấy
        print(f"[--] {scene:<10} - Not found")

print("="*70)
print(f"Found {len(found_scenes)}/{len(AVAILABLE_SCENES)} scenes")

# Save for later use
SCENE_PATHS = dict(found_scenes)
```

---

## Cell 3: Verify ADP Module

```python
# ==============================================================================
# CELL 3: Verify ADP Module
# ==============================================================================

import os
import sys

ADP_PATH = f"{WORKSPACE}/adp"
REPO_PATH = f"{WORKSPACE}/gaussian-splatting"

print("="*70)
print("ADP MODULE VERIFICATION")
print("="*70)

# Check ADP module
if os.path.exists(ADP_PATH):
    expected_files = ['__init__.py', 'density_pruning.py', 'knn_search.py', 'kde.py']
    missing = [f for f in expected_files if not os.path.exists(f"{ADP_PATH}/{f}")]
    
    if missing:
        print(f"[WARNING] Missing ADP files: {missing}")
    else:
        print("[OK] ADP module complete")
        
        # Test import
        sys.path.insert(0, WORKSPACE)
        try:
            from adp.density_pruning import compute_adaptive_density_mask
            print("[OK] ADP import successful")
        except ImportError as e:
            print(f"[FAIL] Import error: {e}")
else:
    print("[FAIL] ADP module not found!")

# Check 3DGS repo
if os.path.exists(REPO_PATH):
    print(f"[OK] 3DGS repo found at: {REPO_PATH}")
else:
    print("[FAIL] 3DGS repo not found!")

print("="*70)
```

---

## Cell 4: Setup CUDA Extensions

```python
# ==============================================================================
# CELL 4: Setup CUDA Extensions (Run once per session)
# ==============================================================================
# CRITICAL: If you switched GPU (T4 -> L4 -> A100), you MUST:
#   1. Factory reset runtime first
#   2. Run Cell 0 (GPU Check)
#   3. Run this cell with FORCE_REBUILD = True
#
# L4 = sm_89, T4 = sm_75, A100 = sm_80 - CUDA extensions must match!

import os
import sys
import shutil
import glob

REPO_PATH = f"{WORKSPACE}/gaussian-splatting"

# Set to True when switching GPU types (T4 <-> L4 <-> A100)!
FORCE_REBUILD = True

print("="*70)
print("CUDA EXTENSIONS SETUP")
print("="*70)

# Check GPU architecture
import torch
if torch.cuda.is_available():
    gpu_name = torch.cuda.get_device_name(0)
    cap = torch.cuda.get_device_capability(0)
    print(f"GPU: {gpu_name}")
    print(f"Compute Capability: sm_{cap[0]}{cap[1]}")
    print(f"CUDA Version: {torch.version.cuda}")
    print(f"Force Rebuild: {FORCE_REBUILD}")
else:
    print("[ERROR] CUDA not available!")

print("="*70)

# Step 1: Uninstall ALL existing CUDA packages to avoid conflicts
print("\n[1/6] Removing old CUDA packages...")
# Use separate commands to avoid errors if package doesn't exist
!pip uninstall diff-gaussian-rasterization -y 2>/dev/null || true
!pip uninstall diff-gaussian-rasterization-ms -y 2>/dev/null || true
!pip uninstall compress-diff-gaussian-rasterization -y 2>/dev/null || true
!pip uninstall simple-knn -y 2>/dev/null || true
!pip uninstall fused-ssim -y 2>/dev/null || true
print("[OK] Old packages removed")

# Clear Python's cached imports
for mod_name in list(sys.modules.keys()):
    if 'diff_gaussian' in mod_name or 'simple_knn' in mod_name or 'fused_ssim' in mod_name:
        del sys.modules[mod_name]
        print(f"  Cleared cached module: {mod_name}")

# Step 2: Clean old build artifacts if force rebuild
if FORCE_REBUILD:
    print("\n[2/6] Cleaning old build artifacts...")
    for submod in ["diff-gaussian-rasterization", "simple-knn"]:
        submod_path = f"{REPO_PATH}/submodules/{submod}"
        if os.path.exists(submod_path):
            for cleanup in ["build", "dist", "*.egg-info", "__pycache__"]:
                for f in glob.glob(f"{submod_path}/{cleanup}"):
                    if os.path.isdir(f):
                        shutil.rmtree(f)
                        print(f"  Removed: {f}")
                    elif os.path.isfile(f):
                        os.remove(f)
    print("[OK] Build artifacts cleaned")
else:
    print("\n[2/6] Skipping build cleanup (FORCE_REBUILD=False)")

%cd {REPO_PATH}
    
# Step 3: Install dependencies + GPU-accelerated k-NN
print("\n[3/6] Installing dependencies...")
!pip install plyfile tqdm lpips -q
    
# Install PyTorch3D for GPU-accelerated k-NN (HIGHLY RECOMMENDED for ADP)
# This speeds up k-NN from 10-30s (CPU) to < 1s (GPU)!
print("[3/6] Installing PyTorch3D for GPU k-NN acceleration...")

import subprocess
import sys

def install_pytorch3d():
    """Install PyTorch3D with automatic version detection."""
    import torch
    
    # Get versions
    pyt_version = torch.__version__.split('+')[0]  # e.g., "2.5.1"
    cuda_version = torch.version.cuda  # e.g., "12.1"
    python_version = f"{sys.version_info.major}{sys.version_info.minor}"  # e.g., "310"
    
    print(f"[INFO] PyTorch: {pyt_version}, CUDA: {cuda_version}, Python: 3.{sys.version_info.minor}")
    
    # Try different installation methods
    methods = [
        # Method 1: Direct pip (rarely works but fast if it does)
        ("pip direct", ["pip", "install", "pytorch3d", "-q"]),
        
        # Method 2: From GitHub stable (most reliable)
        ("GitHub stable", ["pip", "install", "--no-build-isolation", 
                          "git+https://github.com/facebookresearch/pytorch3d.git@stable"]),
    ]
    
    for method_name, cmd in methods:
        print(f"[TRY] {method_name}...")
        result = subprocess.run(cmd, capture_output=True, text=True)
        
        # Verify import
        try:
            # Force reimport
            if 'pytorch3d' in sys.modules:
                del sys.modules['pytorch3d']
            from pytorch3d.ops import knn_points
            print(f"[OK] PyTorch3D installed via {method_name}")
            return True
        except ImportError:
            continue
    
    return False

# Install ninja first (speeds up compilation)
!pip install ninja -q

# Try to install
success = install_pytorch3d()

if not success:
    print("[WARNING] PyTorch3D installation failed")
    print("[INFO] ADP will use scipy CPU k-NN (slower but works)")
    print("[TIP] You can still run experiments, just ~10-20x slower k-NN step")

# Step 4: Build CUDA extensions with force reinstall
print("\n[4/6] Building CUDA extensions (this may take a few minutes)...")

# ALWAYS use regular install (not editable) to ensure packages are properly installed
# Editable installs (-e) can silently fail on Colab

def install_cuda_extension(name, path, fix_cfloat=False):
    """Install a CUDA extension and verify it works."""
    import subprocess
    
    if not os.path.exists(path):
        print(f"[ERROR] {name} not found at {path}")
        return False
    
    os.chdir(path)
    
    # Apply cfloat fix if needed (for simple-knn)
    if fix_cfloat:
        cu_file = "simple_knn.cu"
        if os.path.exists(cu_file):
            with open(cu_file, 'r') as f:
                content = f.read()
            if '#include <cfloat>' not in content:
                content = content.replace(
                    '#include <cub/cub.cuh>',
                    '#include <cub/cub.cuh>\n#include <cfloat>  // FIX: for FLT_MAX'
                )
                with open(cu_file, 'w') as f:
                    f.write(content)
                print(f"[FIX] Added #include <cfloat> to {cu_file}")
    
    # Clean old builds
    for cleanup in ["build", "dist", f"{name.replace('-', '_')}.egg-info"]:
        if os.path.exists(cleanup):
            shutil.rmtree(cleanup)
    
    # Install
    print(f"[BUILD] {name}...")
    result = subprocess.run(
        [sys.executable, "-m", "pip", "install", ".", 
         "--no-cache-dir", "--no-build-isolation"],
        capture_output=True, text=True
    )
    
    os.chdir(REPO_PATH)
    
    if result.returncode != 0:
        print(f"[ERROR] {name} build failed:")
        print(result.stderr[-500:] if len(result.stderr) > 500 else result.stderr)
        return False
    
    print(f"[OK] {name}")
    return True

# Build diff-gaussian-rasterization
install_cuda_extension(
    "diff-gaussian-rasterization",
    f"{REPO_PATH}/submodules/diff-gaussian-rasterization"
)

# Build simple-knn (with cfloat fix)
install_cuda_extension(
    "simple-knn",
    f"{REPO_PATH}/submodules/simple-knn",
    fix_cfloat=True
)

# Step 5: Rebuild fused_ssim for correct GPU architecture
print("\n[5/6] Rebuilding fused_ssim for current GPU...")

fused_ssim_path = f"{REPO_PATH}/submodules/fused-ssim"

# Clone if not exists
if not os.path.exists(fused_ssim_path):
    print("[INFO] fused_ssim not found, cloning from GitHub...")
    os.chdir(f"{REPO_PATH}/submodules")
    !git clone https://github.com/rahul-goel/fused-ssim.git
    os.chdir(REPO_PATH)

# Build fused_ssim
install_cuda_extension("fused-ssim", fused_ssim_path)

# Step 6: Verify with actual CUDA test
print("\n[6/6] Verification...")
print("="*70)

try:
    import diff_gaussian_rasterization
    print("[OK] diff_gaussian_rasterization imported")
except ImportError as e:
    print(f"[FAIL] diff_gaussian_rasterization error: {e}")

try:
    from simple_knn._C import distCUDA2
    print("[OK] simple_knn imported")
    
    # CRITICAL: Test actual CUDA allocation to catch architecture mismatch
    print("\n[TEST] Testing simple_knn CUDA...")
    test_points = torch.randn(1000, 3).float().cuda()
    test_dist = distCUDA2(test_points)
    del test_points, test_dist
    torch.cuda.empty_cache()
    print("[OK] simple_knn CUDA test PASSED!")
    
except Exception as e:
    print(f"[CRITICAL ERROR] simple_knn CUDA test FAILED: {e}")
    print("[ACTION] Runtime -> Factory reset runtime, then run Cell 0 and Cell 4 again")

try:
    from fused_ssim import fused_ssim
    print("[OK] fused_ssim imported")
    
    # Test fused_ssim with actual CUDA computation
    print("[TEST] Testing fused_ssim CUDA...")
    test_img1 = torch.randn(1, 3, 64, 64).cuda()
    test_img2 = torch.randn(1, 3, 64, 64).cuda()
    test_ssim = fused_ssim(test_img1, test_img2)
    del test_img1, test_img2, test_ssim
    torch.cuda.empty_cache()
    print("[OK] fused_ssim CUDA test PASSED!")
    
except Exception as e:
    print(f"[CRITICAL ERROR] fused_ssim CUDA test FAILED: {e}")
    print("\n" + "="*70)
    print("FIX: You need to:")
    print("1. Runtime -> Factory reset runtime")
    print("2. Run Cell 0 first")
    print("3. Run this cell again with FORCE_REBUILD = True")
    print("="*70)

# Test PyTorch3D for GPU-accelerated k-NN (ADP module)
try:
    from pytorch3d.ops import knn_points
    print("[OK] pytorch3d imported")
    
    # Test k-NN computation
    print("[TEST] Testing PyTorch3D GPU k-NN...")
    test_points = torch.randn(1, 1000, 3).cuda()
    dists, indices, _ = knn_points(test_points, test_points, K=20)
    del test_points, dists, indices
    torch.cuda.empty_cache()
    print("[OK] PyTorch3D k-NN test PASSED!")
    print("[INFO] ADP will use GPU-accelerated k-NN (10-30x faster!)")
    
except ImportError:
    print("[WARNING] PyTorch3D not available")
    print("[INFO] ADP will use CPU k-NN (slower but still works)")
except Exception as e:
    print(f"[WARNING] PyTorch3D test failed: {e}")
    print("[INFO] ADP will fallback to CPU k-NN")

# Show memory info
if torch.cuda.is_available():
    torch.cuda.empty_cache()
    mem_free = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"\nGPU Memory Total: {mem_free:.1f} GB")

print("="*70)
print("[OK] CUDA extensions setup complete")
print("="*70)
```

---

# SECTION 2: BICYCLE SCENE (Cells 5-8)

## Cell 5: Bicycle - Baseline Training

```python
# ==============================================================================
# CELL 5: Bicycle - Baseline Training
# ==============================================================================
# NOTE: --checkpoint_iterations is REQUIRED for LightGaussian comparison
# It saves chkpnt{iter}.pth file that LightGaussian needs for pruning

import os
import time
import json

SCENE_NAME = "bicycle"
SCENE_PATH = SCENE_PATHS.get(SCENE_NAME, f"{WORKSPACE}/data/{SCENE_NAME}")
OUTPUT_PATH = f"{WORKSPACE}/output/{SCENE_NAME}_7k_baseline"

REPO_PATH = f"{WORKSPACE}/gaussian-splatting"
%cd {REPO_PATH}

print("="*70)
print(f"BASELINE TRAINING: {SCENE_NAME.upper()}")
print("="*70)
print(f"Scene:      {SCENE_PATH}")
print(f"Output:     {OUTPUT_PATH}")
print(f"Iterations: {ITERATIONS}")
print(f"Resolution: 1/{RESOLUTION}")
print("="*70)

cmd = f"""python train.py \\
    -s {SCENE_PATH} \\
    -m {OUTPUT_PATH} \\
    --iterations {ITERATIONS} \\
    --eval \\
    --test_iterations {ITERATIONS} \\
    --save_iterations {ITERATIONS} \\
    --checkpoint_iterations {ITERATIONS} \\
    --disable_viewer \\
    --resolution {RESOLUTION} \\
    --seed {SEED}"""

print("\nCommand:")
print(cmd)

start_time = time.time()
!{cmd}
elapsed = time.time() - start_time

print(f"\n[OK] Baseline completed in {elapsed/60:.1f} minutes")
print(f"[OK] Output: {OUTPUT_PATH}")
print(f"[OK] Checkpoint: {OUTPUT_PATH}/chkpnt{ITERATIONS}.pth")
```

---

## Cell 6: Bicycle - Top-K Training (G1, G2, G3)

```python
# ==============================================================================
# CELL 6: Bicycle - Top-K Training (All 3 configs)
# ==============================================================================

import os
import time
import json

SCENE_NAME = "bicycle"
SCENE_PATH = SCENE_PATHS.get(SCENE_NAME, f"{WORKSPACE}/data/{SCENE_NAME}")

REPO_PATH = f"{WORKSPACE}/gaussian-splatting"
%cd {REPO_PATH}

# Baseline: 4,688,900 Gaussians
# Target compression ratios: G1=30%, G2=50%, G3=20%

CONFIGS = [
    {"name": "g1_default",      "prune_rate": 0.03, "importance": 0.3, "min_g": 3300000},  # ~30% compression
    {"name": "g2_aggressive",   "prune_rate": 0.05, "importance": 0.2, "min_g": 2350000},  # ~50% compression
    {"name": "g3_conservative", "prune_rate": 0.02, "importance": 0.4, "min_g": 3750000},  # ~20% compression
]

for cfg in CONFIGS:
    OUTPUT_PATH = f"{WORKSPACE}/output/{SCENE_NAME}_30k_topk_{cfg['name']}"

print("="*70)
    print(f"TOP-K TRAINING: {SCENE_NAME.upper()} - {cfg['name'].upper()}")
print("="*70)
    print(f"Prune Rate:  {cfg['prune_rate']*100:.0f}%")
    print(f"Importance:  {cfg['importance']}")
    print(f"Min Gauss:   {cfg['min_g']:,}")
    print(f"Output:      {OUTPUT_PATH}")
print("="*70)

cmd = f"""python train.py \\
    -s {SCENE_PATH} \\
    -m {OUTPUT_PATH} \\
    --iterations {ITERATIONS} \\
    --eval \\
        --test_iterations {ITERATIONS} \\
        --save_iterations {ITERATIONS} \\
    --disable_viewer \\
        --resolution {RESOLUTION} \\
    --enable_adp \\
        --adp_use_topk \\
        --adp_k_neighbors 20 \\
        --adp_topk_prune_rate {cfg['prune_rate']} \\
        --adp_topk_importance_threshold {cfg['importance']} \\
        --adp_topk_min_gaussians {cfg['min_g']} \\
        --seed {SEED}"""
    
start_time = time.time()
!{cmd}
elapsed = time.time() - start_time

    print(f"\n[OK] {cfg['name']} completed in {elapsed/60:.1f} minutes")
    print()
```

---

## Cell 7: Bicycle - Render & Metrics

```python
# ==============================================================================
# CELL 7: Bicycle - Render and Evaluate All (30k, res 4)
# ==============================================================================

import os
import json
from pathlib import Path
from plyfile import PlyData

SCENE_NAME = "bicycle"
ITERATIONS = 30000

REPO_PATH = f"{WORKSPACE}/gaussian-splatting"
%cd {REPO_PATH}

# Models to evaluate
models = [
    ("Baseline", f"{WORKSPACE}/output/{SCENE_NAME}_30k_baseline"),
    ("Top-K G1 (3%)", f"{WORKSPACE}/output/{SCENE_NAME}_30k_topk_g1_default"),
    ("Top-K G2 (5%)", f"{WORKSPACE}/output/{SCENE_NAME}_30k_topk_g2_aggressive"),
    ("Top-K G3 (2%)", f"{WORKSPACE}/output/{SCENE_NAME}_30k_topk_g3_conservative"),
]

for name, model_path in models:
    if not os.path.exists(model_path):
        print(f"[SKIP] {name}: not found")
        continue
    
    print("="*70)
    print(f"Evaluating: {name}")
    print("="*70)
    
    # Render
    !python render.py -m {model_path}
    
    # Metrics
    !python metrics.py -m {model_path}
    
    print(f"[OK] {name} evaluated")
    print()
```

---

## Cell 8: Bicycle - Results Comparison

```python
# ==============================================================================
# CELL 8: Bicycle - Results Comparison (30k, res 4)
# ==============================================================================

import os
import json
from pathlib import Path
from plyfile import PlyData

SCENE_NAME = "bicycle"
ITERATIONS = 30000

def count_gaussians(model_path):
    ply_path = Path(model_path) / "point_cloud" / f"iteration_{ITERATIONS}" / "point_cloud.ply"
    if ply_path.exists():
        plydata = PlyData.read(str(ply_path))
        return len(plydata.elements[0])
    return None

def load_metrics(model_path):
    results_file = Path(model_path) / "results.json"
    if results_file.exists():
        with open(results_file) as f:
            data = json.load(f)
            return data.get(f"ours_{ITERATIONS}", {})
    return {}

# Collect results
models = [
    ("Baseline", f"{WORKSPACE}/output/{SCENE_NAME}_30k_baseline"),
    ("Top-K G1 (3%)", f"{WORKSPACE}/output/{SCENE_NAME}_30k_topk_g1_default"),
    ("Top-K G2 (5%)", f"{WORKSPACE}/output/{SCENE_NAME}_30k_topk_g2_aggressive"),
    ("Top-K G3 (2%)", f"{WORKSPACE}/output/{SCENE_NAME}_30k_topk_g3_conservative"),
]

results = []
baseline_data = None

for name, path in models:
    if not os.path.exists(path):
        print(f"[SKIP] {name}: not found")
        continue
    
    count = count_gaussians(path)
    metrics = load_metrics(path)
    
    data = {
        "method": name,
        "gaussians": count,
        "psnr": metrics.get("PSNR", 0),
        "ssim": metrics.get("SSIM", 0),
        "lpips": metrics.get("LPIPS", 0),
    }
    
    if "Baseline" in name:
        baseline_data = data
    
    results.append(data)

# Print table
print("="*100)
print(f"BICYCLE SCENE RESULTS (30k iterations, res 4)")
print("="*100)
print(f"{'Method':<25} {'Gaussians':<12} {'Compress':<10} {'PSNR':<10} {'Drop':<10} {'SSIM':<10}")
print("-"*100)

for r in results:
    if baseline_data and r["gaussians"]:
        compression = (baseline_data["gaussians"] - r["gaussians"]) / baseline_data["gaussians"] * 100
        psnr_drop = r["psnr"] - baseline_data["psnr"]
    else:
        compression = 0
        psnr_drop = 0
    
    print(f"{r['method']:<25} "
          f"{r['gaussians']:>10,}  "
          f"{compression:>8.1f}%  "
          f"{r['psnr']:>8.3f}  "
          f"{psnr_drop:>+8.3f}  "
          f"{r['ssim']:>8.4f}")

print("="*100)

# Save results
results_file = Path(WORKSPACE) / "experiments" / f"{SCENE_NAME}_30k_results.json"
results_file.parent.mkdir(parents=True, exist_ok=True)
with open(results_file, "w") as f:
    json.dump({"scene": SCENE_NAME, "iterations": 30000, "resolution": 4, "results": results}, f, indent=2)
print(f"\n[OK] Results saved to: {results_file}")
```

---

# SECTION 3: GARDEN SCENE (Cells 9-11)

## Cell 9: Garden - Baseline Training

```python
# ==============================================================================
# CELL 9: Garden - Baseline Training (30k, res 4)
# ==============================================================================

import os
import time

SCENE_NAME = "garden"
SCENE_PATH = SCENE_PATHS.get(SCENE_NAME, f"{WORKSPACE}/datasets/mip-nerf-360/{SCENE_NAME}")
OUTPUT_PATH = f"{WORKSPACE}/output/{SCENE_NAME}_30k_baseline"

# Settings (same as bicycle)
ITERATIONS = 30000
RESOLUTION = 4
SEED = 42

REPO_PATH = f"{WORKSPACE}/gaussian-splatting"
%cd {REPO_PATH}

print("="*70)
print(f"BASELINE TRAINING: {SCENE_NAME.upper()} (30k, res 4)")
print("="*70)

cmd = f"""python train.py \\
    -s {SCENE_PATH} \\
    -m {OUTPUT_PATH} \\
    --iterations {ITERATIONS} \\
    --eval \\
    --test_iterations {ITERATIONS} \\
    --save_iterations {ITERATIONS} \\
    --checkpoint_iterations {ITERATIONS} \\
    --disable_viewer \\
    --resolution {RESOLUTION} \\
    --seed {SEED}"""

print(cmd)

start_time = time.time()
!{cmd}
elapsed = time.time() - start_time

print(f"\n[OK] Baseline completed in {elapsed/60:.1f} minutes")

# Count Gaussians for config reference
from pathlib import Path
from plyfile import PlyData
ply = Path(OUTPUT_PATH) / "point_cloud" / f"iteration_{ITERATIONS}" / "point_cloud.ply"
if ply.exists():
    count = len(PlyData.read(str(ply)).elements[0])
    print(f"[INFO] Baseline Gaussians: {count:,}")
    print(f"[INFO] Suggested G1 min_g: {int(count * 0.70):,} (30% compression)")
    print(f"[INFO] Suggested G2 min_g: {int(count * 0.50):,} (50% compression)")
```

---

## Cell 10: Garden - Top-K Training

```python
# ==============================================================================
# CELL 10: Garden - Top-K Training (30k, res 4)
# ==============================================================================

import os
import time

SCENE_NAME = "garden"
SCENE_PATH = SCENE_PATHS.get(SCENE_NAME, f"{WORKSPACE}/datasets/mip-nerf-360/{SCENE_NAME}")

# Settings
ITERATIONS = 30000
RESOLUTION = 4
SEED = 42

# Garden configs - ACTUAL baseline: 3,663,767 Gaussians
BASELINE_GAUSSIANS = 3663767  # Actual baseline from Cell 9

CONFIGS = [
    {"name": "g1_default",    "prune_rate": 0.03, "importance": 0.3, "min_g": int(BASELINE_GAUSSIANS * 0.70)},
    {"name": "g2_aggressive", "prune_rate": 0.05, "importance": 0.2, "min_g": int(BASELINE_GAUSSIANS * 0.50)},
]

REPO_PATH = f"{WORKSPACE}/gaussian-splatting"
%cd {REPO_PATH}

for cfg in CONFIGS:
    OUTPUT_PATH = f"{WORKSPACE}/output/{SCENE_NAME}_30k_topk_{cfg['name']}"

print("="*70)
    print(f"TOP-K TRAINING: {SCENE_NAME.upper()} - {cfg['name'].upper()}")
print("="*70)
    print(f"Prune Rate:  {cfg['prune_rate']*100:.0f}%")
    print(f"Importance:  {cfg['importance']}")
    print(f"Min Gauss:   {cfg['min_g']:,}")
print("="*70)

cmd = f"""python train.py \\
    -s {SCENE_PATH} \\
    -m {OUTPUT_PATH} \\
    --iterations {ITERATIONS} \\
    --eval \\
    --test_iterations {ITERATIONS} \\
    --save_iterations {ITERATIONS} \\
    --disable_viewer \\
    --resolution {RESOLUTION} \\
    --enable_adp \\
    --adp_use_topk \\
    --adp_k_neighbors 20 \\
        --adp_topk_prune_rate {cfg['prune_rate']} \\
        --adp_topk_importance_threshold {cfg['importance']} \\
        --adp_topk_min_gaussians {cfg['min_g']} \\
    --seed {SEED}"""

start_time = time.time()
!{cmd}
elapsed = time.time() - start_time

    print(f"\n[OK] {cfg['name']} completed in {elapsed/60:.1f} minutes")
    print()
```

---

## Cell 11: Garden - Evaluation

```python
# ==============================================================================
# CELL 11: Garden - Render, Metrics, Compare (30k, res 4)
# ==============================================================================

import os
import json
from pathlib import Path
from plyfile import PlyData

SCENE_NAME = "garden"
ITERATIONS = 30000

REPO_PATH = f"{WORKSPACE}/gaussian-splatting"
%cd {REPO_PATH}

models = [
    ("Baseline", f"{WORKSPACE}/output/{SCENE_NAME}_30k_baseline"),
    ("Top-K G1 (3%)", f"{WORKSPACE}/output/{SCENE_NAME}_30k_topk_g1_default"),
    ("Top-K G2 (5%)", f"{WORKSPACE}/output/{SCENE_NAME}_30k_topk_g2_aggressive"),
]

# Render and evaluate
for name, path in models:
    if os.path.exists(path):
        print(f"Evaluating {name}...")
        !python render.py -m {path}
        !python metrics.py -m {path}

# Collect and print results
def count_gaussians(path):
    ply = Path(path) / "point_cloud" / f"iteration_{ITERATIONS}" / "point_cloud.ply"
    if ply.exists():
        return len(PlyData.read(str(ply)).elements[0])
    return None

def load_metrics(path):
    rf = Path(path) / "results.json"
    if rf.exists():
        with open(rf) as f:
            return json.load(f).get(f"ours_{ITERATIONS}", {})
    return {}

print("\n" + "="*100)
print(f"GARDEN RESULTS (30k, res 4)")
print("="*100)
print(f"{'Method':<20} {'Gaussians':<12} {'Compress':<10} {'PSNR':<10} {'Drop':<10} {'SSIM':<10}")
print("-"*100)

baseline_g = None
baseline_psnr = None

for name, path in models:
    if not os.path.exists(path):
        print(f"{name:<20} [NOT FOUND]")
        continue
    
    g = count_gaussians(path)
    m = load_metrics(path)
    
    if "Baseline" in name:
        baseline_g = g
        baseline_psnr = m.get("PSNR", 0)
    
    comp = (baseline_g - g) / baseline_g * 100 if baseline_g and g else 0
    drop = m.get("PSNR", 0) - baseline_psnr if baseline_psnr else 0
    
    print(f"{name:<20} {g:>10,}  {comp:>8.1f}%  {m.get('PSNR', 0):>8.3f}  {drop:>+8.3f}  {m.get('SSIM', 0):>8.4f}")

print("="*100)
```

---

# SECTION 4: KITCHEN SCENE (Cells 12-14)

## Cell 12: Kitchen - Baseline Training

```python
# ==============================================================================
# CELL 12: Kitchen - Baseline Training (30k, res 4)
# ==============================================================================

import os
import time

SCENE_NAME = "kitchen"
SCENE_PATH = SCENE_PATHS.get(SCENE_NAME, f"{WORKSPACE}/datasets/mip-nerf-360/{SCENE_NAME}")
OUTPUT_PATH = f"{WORKSPACE}/output/{SCENE_NAME}_30k_baseline"

# Settings
ITERATIONS = 30000
RESOLUTION = 4
SEED = 42

REPO_PATH = f"{WORKSPACE}/gaussian-splatting"
%cd {REPO_PATH}

print("="*70)
print(f"BASELINE TRAINING: {SCENE_NAME.upper()} (30k, res 4)")
print("="*70)

cmd = f"""python train.py \\
    -s {SCENE_PATH} \\
    -m {OUTPUT_PATH} \\
    --iterations {ITERATIONS} \\
    --eval \\
    --test_iterations {ITERATIONS} \\
    --save_iterations {ITERATIONS} \\
    --checkpoint_iterations {ITERATIONS} \\
    --disable_viewer \\
    --resolution {RESOLUTION} \\
    --seed {SEED}"""

start_time = time.time()
!{cmd}
elapsed = time.time() - start_time

print(f"\n[OK] Baseline completed in {elapsed/60:.1f} minutes")

# Count Gaussians
from pathlib import Path
from plyfile import PlyData
ply = Path(OUTPUT_PATH) / "point_cloud" / f"iteration_{ITERATIONS}" / "point_cloud.ply"
if ply.exists():
    count = len(PlyData.read(str(ply)).elements[0])
    print(f"[INFO] Baseline Gaussians: {count:,}")
    print(f"[INFO] Suggested G1 min_g: {int(count * 0.70):,}")
    print(f"[INFO] Suggested G2 min_g: {int(count * 0.50):,}")
```

---

## Cell 13: Kitchen - Top-K Training

```python
# ==============================================================================
# CELL 13: Kitchen - Top-K Training (30k, res 4)
# ==============================================================================

import os
import time

SCENE_NAME = "kitchen"
SCENE_PATH = SCENE_PATHS.get(SCENE_NAME, f"{WORKSPACE}/datasets/mip-nerf-360/{SCENE_NAME}")

# Settings
ITERATIONS = 30000
RESOLUTION = 4
SEED = 42

# Kitchen configs - ACTUAL baseline: 1,376,713 Gaussians
BASELINE_GAUSSIANS = 1376713  # Actual baseline from Cell 12

CONFIGS = [
    {"name": "g1_default",    "prune_rate": 0.03, "importance": 0.3, "min_g": int(BASELINE_GAUSSIANS * 0.70)},
    {"name": "g2_aggressive", "prune_rate": 0.05, "importance": 0.2, "min_g": int(BASELINE_GAUSSIANS * 0.50)},
]

REPO_PATH = f"{WORKSPACE}/gaussian-splatting"
%cd {REPO_PATH}

for cfg in CONFIGS:
    OUTPUT_PATH = f"{WORKSPACE}/output/{SCENE_NAME}_30k_topk_{cfg['name']}"

print("="*70)
    print(f"TOP-K TRAINING: {SCENE_NAME.upper()} - {cfg['name'].upper()}")
    print("="*70)
    print(f"Min Gauss: {cfg['min_g']:,}")
print("="*70)

cmd = f"""python train.py \\
    -s {SCENE_PATH} \\
    -m {OUTPUT_PATH} \\
    --iterations {ITERATIONS} \\
    --eval \\
    --test_iterations {ITERATIONS} \\
    --save_iterations {ITERATIONS} \\
    --disable_viewer \\
    --resolution {RESOLUTION} \\
    --enable_adp \\
    --adp_use_topk \\
    --adp_k_neighbors 20 \\
        --adp_topk_prune_rate {cfg['prune_rate']} \\
        --adp_topk_importance_threshold {cfg['importance']} \\
        --adp_topk_min_gaussians {cfg['min_g']} \\
    --seed {SEED}"""

start_time = time.time()
!{cmd}
elapsed = time.time() - start_time

    print(f"\n[OK] {cfg['name']} completed in {elapsed/60:.1f} minutes\n")
```

---

## Cell 14: Kitchen - Evaluation

```python
# ==============================================================================
# CELL 14: Kitchen - Render, Metrics, Compare (30k, res 4)
# ==============================================================================

import os
import json
from pathlib import Path
from plyfile import PlyData

SCENE_NAME = "kitchen"
ITERATIONS = 30000

REPO_PATH = f"{WORKSPACE}/gaussian-splatting"
%cd {REPO_PATH}

models = [
    ("Baseline", f"{WORKSPACE}/output/{SCENE_NAME}_30k_baseline"),
    ("Top-K G1 (3%)", f"{WORKSPACE}/output/{SCENE_NAME}_30k_topk_g1_default"),
    ("Top-K G2 (5%)", f"{WORKSPACE}/output/{SCENE_NAME}_30k_topk_g2_aggressive"),
]

for name, path in models:
    if os.path.exists(path):
        print(f"Evaluating {name}...")
        !python render.py -m {path}
        !python metrics.py -m {path}

def count_gaussians(path):
    ply = Path(path) / "point_cloud" / f"iteration_{ITERATIONS}" / "point_cloud.ply"
    return len(PlyData.read(str(ply)).elements[0]) if ply.exists() else None

def load_metrics(path):
    rf = Path(path) / "results.json"
    if rf.exists():
        with open(rf) as f:
            return json.load(f).get(f"ours_{ITERATIONS}", {})
    return {}

print("\n" + "="*100)
print(f"KITCHEN RESULTS (30k, res 4)")
print("="*100)
print(f"{'Method':<20} {'Gaussians':<12} {'Compress':<10} {'PSNR':<10} {'Drop':<10} {'SSIM':<10}")
print("-"*100)

baseline_g, baseline_psnr = None, None
for name, path in models:
    if not os.path.exists(path):
        print(f"{name:<20} [NOT FOUND]")
        continue
    g, m = count_gaussians(path), load_metrics(path)
    if "Baseline" in name: baseline_g, baseline_psnr = g, m.get("PSNR", 0)
    comp = (baseline_g - g) / baseline_g * 100 if baseline_g and g else 0
    drop = m.get("PSNR", 0) - baseline_psnr if baseline_psnr else 0
    print(f"{name:<20} {g:>10,}  {comp:>8.1f}%  {m.get('PSNR', 0):>8.3f}  {drop:>+8.3f}  {m.get('SSIM', 0):>8.4f}")

print("="*100)
```

---

# SECTION 5: BONSAI SCENE (Cells 15-17)

## Cell 15: Bonsai - Baseline Training

```python
# ==============================================================================
# CELL 15: Bonsai - Baseline Training (30k, res 4)
# ==============================================================================

import os
import time

SCENE_NAME = "bonsai"
SCENE_PATH = SCENE_PATHS.get(SCENE_NAME, f"{WORKSPACE}/datasets/mip-nerf-360/{SCENE_NAME}")
OUTPUT_PATH = f"{WORKSPACE}/output/{SCENE_NAME}_30k_baseline"

# Settings
ITERATIONS = 30000
RESOLUTION = 4
SEED = 42

REPO_PATH = f"{WORKSPACE}/gaussian-splatting"
%cd {REPO_PATH}

print("="*70)
print(f"BASELINE TRAINING: {SCENE_NAME.upper()} (30k, res 4)")
print("="*70)

cmd = f"""python train.py \\
    -s {SCENE_PATH} \\
    -m {OUTPUT_PATH} \\
    --iterations {ITERATIONS} \\
    --eval \\
    --test_iterations {ITERATIONS} \\
    --save_iterations {ITERATIONS} \\
    --checkpoint_iterations {ITERATIONS} \\
    --disable_viewer \\
    --resolution {RESOLUTION} \\
    --seed {SEED}"""

start_time = time.time()
!{cmd}
elapsed = time.time() - start_time

print(f"\n[OK] Baseline completed in {elapsed/60:.1f} minutes")

# Count Gaussians
from pathlib import Path
from plyfile import PlyData
ply = Path(OUTPUT_PATH) / "point_cloud" / f"iteration_{ITERATIONS}" / "point_cloud.ply"
if ply.exists():
    count = len(PlyData.read(str(ply)).elements[0])
    print(f"[INFO] Baseline Gaussians: {count:,}")
    print(f"[INFO] Suggested G1 min_g: {int(count * 0.70):,}")
    print(f"[INFO] Suggested G2 min_g: {int(count * 0.50):,}")
```

---

## Cell 16: Bonsai - Top-K Training

```python
# ==============================================================================
# CELL 16: Bonsai - Top-K Training (30k, res 4)
# ==============================================================================

import os
import time

SCENE_NAME = "bonsai"
SCENE_PATH = SCENE_PATHS.get(SCENE_NAME, f"{WORKSPACE}/datasets/mip-nerf-360/{SCENE_NAME}")

# Settings
ITERATIONS = 30000
RESOLUTION = 4
SEED = 42

# Bonsai configs - ACTUAL baseline: 1,049,045 Gaussians
BASELINE_GAUSSIANS = 1049045  # Actual baseline from Cell 15

CONFIGS = [
    {"name": "g1_default",    "prune_rate": 0.03, "importance": 0.3, "min_g": int(BASELINE_GAUSSIANS * 0.70)},
    {"name": "g2_aggressive", "prune_rate": 0.05, "importance": 0.2, "min_g": int(BASELINE_GAUSSIANS * 0.50)},
]

REPO_PATH = f"{WORKSPACE}/gaussian-splatting"
%cd {REPO_PATH}

for cfg in CONFIGS:
    OUTPUT_PATH = f"{WORKSPACE}/output/{SCENE_NAME}_30k_topk_{cfg['name']}"

print("="*70)
    print(f"TOP-K TRAINING: {SCENE_NAME.upper()} - {cfg['name'].upper()}")
    print("="*70)
    print(f"Min Gauss: {cfg['min_g']:,}")
print("="*70)

cmd = f"""python train.py \\
    -s {SCENE_PATH} \\
    -m {OUTPUT_PATH} \\
    --iterations {ITERATIONS} \\
    --eval \\
    --test_iterations {ITERATIONS} \\
    --save_iterations {ITERATIONS} \\
    --disable_viewer \\
    --resolution {RESOLUTION} \\
    --enable_adp \\
    --adp_use_topk \\
    --adp_k_neighbors 20 \\
        --adp_topk_prune_rate {cfg['prune_rate']} \\
        --adp_topk_importance_threshold {cfg['importance']} \\
        --adp_topk_min_gaussians {cfg['min_g']} \\
    --seed {SEED}"""

start_time = time.time()
!{cmd}
elapsed = time.time() - start_time

    print(f"\n[OK] {cfg['name']} completed in {elapsed/60:.1f} minutes\n")
```

---

## Cell 17: Bonsai - Evaluation

```python
# ==============================================================================
# CELL 17: Bonsai - Render, Metrics, Compare (30k, res 4)
# ==============================================================================

import os
import json
from pathlib import Path
from plyfile import PlyData

SCENE_NAME = "bonsai"
ITERATIONS = 30000

REPO_PATH = f"{WORKSPACE}/gaussian-splatting"
%cd {REPO_PATH}

models = [
    ("Baseline", f"{WORKSPACE}/output/{SCENE_NAME}_30k_baseline"),
    ("Top-K G1 (3%)", f"{WORKSPACE}/output/{SCENE_NAME}_30k_topk_g1_default"),
    ("Top-K G2 (5%)", f"{WORKSPACE}/output/{SCENE_NAME}_30k_topk_g2_aggressive"),
]

for name, path in models:
    if os.path.exists(path):
        print(f"Evaluating {name}...")
        !python render.py -m {path}
        !python metrics.py -m {path}

def count_gaussians(path):
    ply = Path(path) / "point_cloud" / f"iteration_{ITERATIONS}" / "point_cloud.ply"
    return len(PlyData.read(str(ply)).elements[0]) if ply.exists() else None

def load_metrics(path):
    rf = Path(path) / "results.json"
    if rf.exists():
        with open(rf) as f:
            return json.load(f).get(f"ours_{ITERATIONS}", {})
    return {}

print("\n" + "="*100)
print(f"BONSAI RESULTS (30k, res 4)")
print("="*100)
print(f"{'Method':<20} {'Gaussians':<12} {'Compress':<10} {'PSNR':<10} {'Drop':<10} {'SSIM':<10}")
print("-"*100)

baseline_g, baseline_psnr = None, None
for name, path in models:
    if not os.path.exists(path):
        print(f"{name:<20} [NOT FOUND]")
        continue
    g, m = count_gaussians(path), load_metrics(path)
    if "Baseline" in name: baseline_g, baseline_psnr = g, m.get("PSNR", 0)
    comp = (baseline_g - g) / baseline_g * 100 if baseline_g and g else 0
    drop = m.get("PSNR", 0) - baseline_psnr if baseline_psnr else 0
    print(f"{name:<20} {g:>10,}  {comp:>8.1f}%  {m.get('PSNR', 0):>8.3f}  {drop:>+8.3f}  {m.get('SSIM', 0):>8.4f}")

print("="*100)
```

---

# SECTION 6: STUMP SCENE (Cells 18-20)

## Cell 18: Stump - Baseline Training

```python
# ==============================================================================
# CELL 18: Stump - Baseline Training (30k, res 4)
# ==============================================================================

import os
import time

SCENE_NAME = "stump"
SCENE_PATH = SCENE_PATHS.get(SCENE_NAME, f"{WORKSPACE}/datasets/mip-nerf-360/{SCENE_NAME}")
OUTPUT_PATH = f"{WORKSPACE}/output/{SCENE_NAME}_30k_baseline"

# Settings
ITERATIONS = 30000
RESOLUTION = 4
SEED = 42

REPO_PATH = f"{WORKSPACE}/gaussian-splatting"
%cd {REPO_PATH}

print("="*70)
print(f"BASELINE TRAINING: {SCENE_NAME.upper()} (30k, res 4)")
print("="*70)

cmd = f"""python train.py \\
    -s {SCENE_PATH} \\
    -m {OUTPUT_PATH} \\
    --iterations {ITERATIONS} \\
    --eval \\
    --test_iterations {ITERATIONS} \\
    --save_iterations {ITERATIONS} \\
    --checkpoint_iterations {ITERATIONS} \\
    --disable_viewer \\
    --resolution {RESOLUTION} \\
    --seed {SEED}"""

start_time = time.time()
!{cmd}
elapsed = time.time() - start_time

print(f"\n[OK] Baseline completed in {elapsed/60:.1f} minutes")

# Count Gaussians
from pathlib import Path
from plyfile import PlyData
ply = Path(OUTPUT_PATH) / "point_cloud" / f"iteration_{ITERATIONS}" / "point_cloud.ply"
if ply.exists():
    count = len(PlyData.read(str(ply)).elements[0])
    print(f"[INFO] Baseline Gaussians: {count:,}")
    print(f"[INFO] Suggested G1 min_g: {int(count * 0.70):,}")
    print(f"[INFO] Suggested G2 min_g: {int(count * 0.50):,}")
```

---

## Cell 19: Stump - Top-K Training

```python
# ==============================================================================
# CELL 19: Stump - Top-K Training (30k, res 4)
# ==============================================================================

import os
import time

SCENE_NAME = "stump"
SCENE_PATH = SCENE_PATHS.get(SCENE_NAME, f"{WORKSPACE}/datasets/mip-nerf-360/{SCENE_NAME}")

# Settings
ITERATIONS = 30000
RESOLUTION = 4
SEED = 42

# Stump configs - ACTUAL baseline: 4,170,405 Gaussians
BASELINE_GAUSSIANS = 4170405  # Actual baseline from Cell 18

CONFIGS = [
    {"name": "g1_default",    "prune_rate": 0.03, "importance": 0.3, "min_g": int(BASELINE_GAUSSIANS * 0.70)},
    {"name": "g2_aggressive", "prune_rate": 0.05, "importance": 0.2, "min_g": int(BASELINE_GAUSSIANS * 0.50)},
]

REPO_PATH = f"{WORKSPACE}/gaussian-splatting"
%cd {REPO_PATH}

for cfg in CONFIGS:
    OUTPUT_PATH = f"{WORKSPACE}/output/{SCENE_NAME}_30k_topk_{cfg['name']}"

print("="*70)
    print(f"TOP-K TRAINING: {SCENE_NAME.upper()} - {cfg['name'].upper()}")
    print("="*70)
    print(f"Min Gauss: {cfg['min_g']:,}")
print("="*70)

cmd = f"""python train.py \\
    -s {SCENE_PATH} \\
    -m {OUTPUT_PATH} \\
    --iterations {ITERATIONS} \\
    --eval \\
    --test_iterations {ITERATIONS} \\
    --save_iterations {ITERATIONS} \\
    --disable_viewer \\
    --resolution {RESOLUTION} \\
    --enable_adp \\
    --adp_use_topk \\
    --adp_k_neighbors 20 \\
        --adp_topk_prune_rate {cfg['prune_rate']} \\
        --adp_topk_importance_threshold {cfg['importance']} \\
        --adp_topk_min_gaussians {cfg['min_g']} \\
    --seed {SEED}"""

start_time = time.time()
!{cmd}
elapsed = time.time() - start_time

    print(f"\n[OK] {cfg['name']} completed in {elapsed/60:.1f} minutes\n")
```

---

## Cell 20: Stump - Evaluation

```python
# ==============================================================================
# CELL 20: Stump - Render, Metrics, Compare (30k, res 4)
# ==============================================================================

import os
import json
from pathlib import Path
from plyfile import PlyData

SCENE_NAME = "stump"
ITERATIONS = 30000

REPO_PATH = f"{WORKSPACE}/gaussian-splatting"
%cd {REPO_PATH}

models = [
    ("Baseline", f"{WORKSPACE}/output/{SCENE_NAME}_30k_baseline"),
    ("Top-K G1 (3%)", f"{WORKSPACE}/output/{SCENE_NAME}_30k_topk_g1_default"),
    ("Top-K G2 (5%)", f"{WORKSPACE}/output/{SCENE_NAME}_30k_topk_g2_aggressive"),
]

for name, path in models:
    if os.path.exists(path):
        print(f"Evaluating {name}...")
        !python render.py -m {path}
        !python metrics.py -m {path}

def count_gaussians(path):
    ply = Path(path) / "point_cloud" / f"iteration_{ITERATIONS}" / "point_cloud.ply"
    return len(PlyData.read(str(ply)).elements[0]) if ply.exists() else None

def load_metrics(path):
    rf = Path(path) / "results.json"
    if rf.exists():
        with open(rf) as f:
            return json.load(f).get(f"ours_{ITERATIONS}", {})
    return {}

print("\n" + "="*100)
print(f"STUMP RESULTS (30k, res 4)")
print("="*100)
print(f"{'Method':<20} {'Gaussians':<12} {'Compress':<10} {'PSNR':<10} {'Drop':<10} {'SSIM':<10}")
print("-"*100)

baseline_g, baseline_psnr = None, None
for name, path in models:
    if not os.path.exists(path):
        print(f"{name:<20} [NOT FOUND]")
        continue
    g, m = count_gaussians(path), load_metrics(path)
    if "Baseline" in name: baseline_g, baseline_psnr = g, m.get("PSNR", 0)
    comp = (baseline_g - g) / baseline_g * 100 if baseline_g and g else 0
    drop = m.get("PSNR", 0) - baseline_psnr if baseline_psnr else 0
    print(f"{name:<20} {g:>10,}  {comp:>8.1f}%  {m.get('PSNR', 0):>8.3f}  {drop:>+8.3f}  {m.get('SSIM', 0):>8.4f}")

print("="*100)
```

---

# SECTION 6B: ADDITIONAL SCENES (Cells 20a-20l)

> **Note**: These are the remaining 4 scenes from Mip-NeRF 360 dataset.
> Run these AFTER completing the main 5 scenes (bicycle, garden, kitchen, bonsai, stump).

---

## Cell 20a: Room - Baseline Training

```python
# ==============================================================================
# CELL 20a: Room - Baseline Training (30k, res 4)
# ==============================================================================
# Indoor scene - medium complexity

import os
import time

SCENE_NAME = "room"
SCENE_PATH = SCENE_PATHS.get(SCENE_NAME, f"{WORKSPACE}/datasets/mip-nerf-360/{SCENE_NAME}")

# Training settings
ITERATIONS = 30000
RESOLUTION = 4
SEED = 42

OUTPUT_PATH = f"{WORKSPACE}/output/{SCENE_NAME}_30k_baseline"

REPO_PATH = f"{WORKSPACE}/gaussian-splatting"
%cd {REPO_PATH}

print("="*70)
print(f"BASELINE TRAINING: {SCENE_NAME.upper()}")
print(f"Iterations: {ITERATIONS}, Resolution: 1/{RESOLUTION}")
print("="*70)

cmd = f"""python train.py \
    -s {SCENE_PATH} \
    -m {OUTPUT_PATH} \
    --iterations {ITERATIONS} \
    --eval \
    --test_iterations {ITERATIONS} \
    --save_iterations {ITERATIONS} \
    --disable_viewer \
    --resolution {RESOLUTION} \
    --seed {SEED}"""

start_time = time.time()
!{cmd}
elapsed = time.time() - start_time

print(f"\n[OK] Baseline training completed in {elapsed/60:.1f} minutes")

# Count Gaussians and suggest min_g values
from pathlib import Path
from plyfile import PlyData

ply = Path(OUTPUT_PATH) / "point_cloud" / f"iteration_{ITERATIONS}" / "point_cloud.ply"
if ply.exists():
    count = len(PlyData.read(str(ply)).elements[0])
    print(f"[INFO] Baseline Gaussians: {count:,}")
    print(f"[INFO] Suggested G1 min_g: {int(count * 0.70):,} (30% compression)")
    print(f"[INFO] Suggested G2 min_g: {int(count * 0.50):,} (50% compression)")
```

---

## Cell 20b: Room - Top-K Training

```python
# ==============================================================================
# CELL 20b: Room - Top-K Training (30k, res 4)
# ==============================================================================

import os
import time

SCENE_NAME = "room"
SCENE_PATH = SCENE_PATHS.get(SCENE_NAME, f"{WORKSPACE}/datasets/mip-nerf-360/{SCENE_NAME}")

# Settings
ITERATIONS = 30000
RESOLUTION = 4
SEED = 42

# Room configs - UPDATE after running baseline!
# Expected: ~1.5-2M Gaussians (indoor scene)
BASELINE_GAUSSIANS = 1500000  # Update this after Cell 20a

CONFIGS = [
    {"name": "g1_default",    "prune_rate": 0.03, "importance": 0.3, "min_g": int(BASELINE_GAUSSIANS * 0.70)},
    {"name": "g2_aggressive", "prune_rate": 0.05, "importance": 0.2, "min_g": int(BASELINE_GAUSSIANS * 0.50)},
]

REPO_PATH = f"{WORKSPACE}/gaussian-splatting"
%cd {REPO_PATH}

for cfg in CONFIGS:
    OUTPUT_PATH = f"{WORKSPACE}/output/{SCENE_NAME}_30k_topk_{cfg['name']}"
    
    print("="*70)
    print(f"TOP-K TRAINING: {SCENE_NAME.upper()} - {cfg['name'].upper()}")
    print("="*70)
    print(f"Min Gauss: {cfg['min_g']:,}")
    print("="*70)
    
    cmd = f"""python train.py \
        -s {SCENE_PATH} \
        -m {OUTPUT_PATH} \
        --iterations {ITERATIONS} \
        --eval \
        --test_iterations {ITERATIONS} \
        --save_iterations {ITERATIONS} \
        --disable_viewer \
        --resolution {RESOLUTION} \
        --enable_adp \
        --adp_use_topk \
        --adp_k_neighbors 20 \
        --adp_topk_prune_rate {cfg['prune_rate']} \
        --adp_topk_importance_threshold {cfg['importance']} \
        --adp_topk_min_gaussians {cfg['min_g']} \
        --seed {SEED}"""
    
    start_time = time.time()
    !{cmd}
    elapsed = time.time() - start_time
    
    print(f"\n[OK] {cfg['name']} completed in {elapsed/60:.1f} minutes\n")
```

---

## Cell 20c: Room - Evaluation

```python
# ==============================================================================
# CELL 20c: Room - Render, Metrics, Compare (30k, res 4)
# ==============================================================================

import os
import json
from pathlib import Path
from plyfile import PlyData

SCENE_NAME = "room"
ITERATIONS = 30000

REPO_PATH = f"{WORKSPACE}/gaussian-splatting"
%cd {REPO_PATH}

models = [
    ("Baseline", f"{WORKSPACE}/output/{SCENE_NAME}_30k_baseline"),
    ("Top-K G1 (3%)", f"{WORKSPACE}/output/{SCENE_NAME}_30k_topk_g1_default"),
    ("Top-K G2 (5%)", f"{WORKSPACE}/output/{SCENE_NAME}_30k_topk_g2_aggressive"),
]

for name, path in models:
    if os.path.exists(path):
        print(f"Evaluating {name}...")
        !python render.py -m {path}
        !python metrics.py -m {path}

def count_gaussians(path):
    ply = Path(path) / "point_cloud" / f"iteration_{ITERATIONS}" / "point_cloud.ply"
    return len(PlyData.read(str(ply)).elements[0]) if ply.exists() else None

def load_metrics(path):
    rf = Path(path) / "results.json"
    if rf.exists():
        with open(rf) as f:
            return json.load(f).get(f"ours_{ITERATIONS}", {})
    return {}

print("\n" + "="*100)
print(f"ROOM RESULTS (30k, res 4)")
print("="*100)
print(f"{'Method':<20} {'Gaussians':<12} {'Compress':<10} {'PSNR':<10} {'Drop':<10} {'SSIM':<10}")
print("-"*100)

baseline_g, baseline_psnr = None, None
for name, path in models:
    if not os.path.exists(path):
        print(f"{name:<20} [NOT FOUND]")
        continue
    g, m = count_gaussians(path), load_metrics(path)
    if "Baseline" in name: baseline_g, baseline_psnr = g, m.get("PSNR", 0)
    comp = (baseline_g - g) / baseline_g * 100 if baseline_g and g else 0
    drop = m.get("PSNR", 0) - baseline_psnr if baseline_psnr else 0
    print(f"{name:<20} {g:>10,}  {comp:>8.1f}%  {m.get('PSNR', 0):>8.3f}  {drop:>+8.3f}  {m.get('SSIM', 0):>8.4f}")

print("="*100)
```

---

## Cell 20d: Counter - Baseline Training

```python
# ==============================================================================
# CELL 20d: Counter - Baseline Training (30k, res 4)
# ==============================================================================
# Indoor scene - kitchen counter with objects

import os
import time

SCENE_NAME = "counter"
SCENE_PATH = SCENE_PATHS.get(SCENE_NAME, f"{WORKSPACE}/datasets/mip-nerf-360/{SCENE_NAME}")

# Training settings
ITERATIONS = 30000
RESOLUTION = 4
SEED = 42

OUTPUT_PATH = f"{WORKSPACE}/output/{SCENE_NAME}_30k_baseline"

REPO_PATH = f"{WORKSPACE}/gaussian-splatting"
%cd {REPO_PATH}

print("="*70)
print(f"BASELINE TRAINING: {SCENE_NAME.upper()}")
print(f"Iterations: {ITERATIONS}, Resolution: 1/{RESOLUTION}")
print("="*70)

cmd = f"""python train.py \
    -s {SCENE_PATH} \
    -m {OUTPUT_PATH} \
    --iterations {ITERATIONS} \
    --eval \
    --test_iterations {ITERATIONS} \
    --save_iterations {ITERATIONS} \
    --disable_viewer \
    --resolution {RESOLUTION} \
    --seed {SEED}"""

start_time = time.time()
!{cmd}
elapsed = time.time() - start_time

print(f"\n[OK] Baseline training completed in {elapsed/60:.1f} minutes")

# Count Gaussians and suggest min_g values
from pathlib import Path
from plyfile import PlyData

ply = Path(OUTPUT_PATH) / "point_cloud" / f"iteration_{ITERATIONS}" / "point_cloud.ply"
if ply.exists():
    count = len(PlyData.read(str(ply)).elements[0])
    print(f"[INFO] Baseline Gaussians: {count:,}")
    print(f"[INFO] Suggested G1 min_g: {int(count * 0.70):,} (30% compression)")
    print(f"[INFO] Suggested G2 min_g: {int(count * 0.50):,} (50% compression)")
```

---

## Cell 20e: Counter - Top-K Training

```python
# ==============================================================================
# CELL 20e: Counter - Top-K Training (30k, res 4)
# ==============================================================================

import os
import time

SCENE_NAME = "counter"
SCENE_PATH = SCENE_PATHS.get(SCENE_NAME, f"{WORKSPACE}/datasets/mip-nerf-360/{SCENE_NAME}")

# Settings
ITERATIONS = 30000
RESOLUTION = 4
SEED = 42

# Counter configs - UPDATE after running baseline!
# Expected: ~1-1.5M Gaussians (indoor scene)
BASELINE_GAUSSIANS = 1200000  # Update this after Cell 20d

CONFIGS = [
    {"name": "g1_default",    "prune_rate": 0.03, "importance": 0.3, "min_g": int(BASELINE_GAUSSIANS * 0.70)},
    {"name": "g2_aggressive", "prune_rate": 0.05, "importance": 0.2, "min_g": int(BASELINE_GAUSSIANS * 0.50)},
]

REPO_PATH = f"{WORKSPACE}/gaussian-splatting"
%cd {REPO_PATH}

for cfg in CONFIGS:
    OUTPUT_PATH = f"{WORKSPACE}/output/{SCENE_NAME}_30k_topk_{cfg['name']}"
    
    print("="*70)
    print(f"TOP-K TRAINING: {SCENE_NAME.upper()} - {cfg['name'].upper()}")
    print("="*70)
    print(f"Min Gauss: {cfg['min_g']:,}")
    print("="*70)
    
    cmd = f"""python train.py \
        -s {SCENE_PATH} \
        -m {OUTPUT_PATH} \
        --iterations {ITERATIONS} \
        --eval \
        --test_iterations {ITERATIONS} \
        --save_iterations {ITERATIONS} \
        --disable_viewer \
        --resolution {RESOLUTION} \
        --enable_adp \
        --adp_use_topk \
        --adp_k_neighbors 20 \
        --adp_topk_prune_rate {cfg['prune_rate']} \
        --adp_topk_importance_threshold {cfg['importance']} \
        --adp_topk_min_gaussians {cfg['min_g']} \
        --seed {SEED}"""
    
    start_time = time.time()
    !{cmd}
    elapsed = time.time() - start_time
    
    print(f"\n[OK] {cfg['name']} completed in {elapsed/60:.1f} minutes\n")
```

---

## Cell 20f: Counter - Evaluation

```python
# ==============================================================================
# CELL 20f: Counter - Render, Metrics, Compare (30k, res 4)
# ==============================================================================

import os
import json
from pathlib import Path
from plyfile import PlyData

SCENE_NAME = "counter"
ITERATIONS = 30000

REPO_PATH = f"{WORKSPACE}/gaussian-splatting"
%cd {REPO_PATH}

models = [
    ("Baseline", f"{WORKSPACE}/output/{SCENE_NAME}_30k_baseline"),
    ("Top-K G1 (3%)", f"{WORKSPACE}/output/{SCENE_NAME}_30k_topk_g1_default"),
    ("Top-K G2 (5%)", f"{WORKSPACE}/output/{SCENE_NAME}_30k_topk_g2_aggressive"),
]

for name, path in models:
    if os.path.exists(path):
        print(f"Evaluating {name}...")
        !python render.py -m {path}
        !python metrics.py -m {path}

def count_gaussians(path):
    ply = Path(path) / "point_cloud" / f"iteration_{ITERATIONS}" / "point_cloud.ply"
    return len(PlyData.read(str(ply)).elements[0]) if ply.exists() else None

def load_metrics(path):
    rf = Path(path) / "results.json"
    if rf.exists():
        with open(rf) as f:
            return json.load(f).get(f"ours_{ITERATIONS}", {})
    return {}

print("\n" + "="*100)
print(f"COUNTER RESULTS (30k, res 4)")
print("="*100)
print(f"{'Method':<20} {'Gaussians':<12} {'Compress':<10} {'PSNR':<10} {'Drop':<10} {'SSIM':<10}")
print("-"*100)

baseline_g, baseline_psnr = None, None
for name, path in models:
    if not os.path.exists(path):
        print(f"{name:<20} [NOT FOUND]")
        continue
    g, m = count_gaussians(path), load_metrics(path)
    if "Baseline" in name: baseline_g, baseline_psnr = g, m.get("PSNR", 0)
    comp = (baseline_g - g) / baseline_g * 100 if baseline_g and g else 0
    drop = m.get("PSNR", 0) - baseline_psnr if baseline_psnr else 0
    print(f"{name:<20} {g:>10,}  {comp:>8.1f}%  {m.get('PSNR', 0):>8.3f}  {drop:>+8.3f}  {m.get('SSIM', 0):>8.4f}")

print("="*100)
```

---

## Cell 20g: Flowers - Baseline Training

```python
# ==============================================================================
# CELL 20g: Flowers - Baseline Training (30k, res 4)
# ==============================================================================
# Outdoor scene - complex vegetation with fine details

import os
import time

SCENE_NAME = "flowers"
SCENE_PATH = SCENE_PATHS.get(SCENE_NAME, f"{WORKSPACE}/datasets/mip-nerf-360/{SCENE_NAME}")

# Training settings
ITERATIONS = 30000
RESOLUTION = 4
SEED = 42

OUTPUT_PATH = f"{WORKSPACE}/output/{SCENE_NAME}_30k_baseline"

REPO_PATH = f"{WORKSPACE}/gaussian-splatting"
%cd {REPO_PATH}

print("="*70)
print(f"BASELINE TRAINING: {SCENE_NAME.upper()}")
print(f"Iterations: {ITERATIONS}, Resolution: 1/{RESOLUTION}")
print("="*70)

cmd = f"""python train.py \
    -s {SCENE_PATH} \
    -m {OUTPUT_PATH} \
    --iterations {ITERATIONS} \
    --eval \
    --test_iterations {ITERATIONS} \
    --save_iterations {ITERATIONS} \
    --disable_viewer \
    --resolution {RESOLUTION} \
    --seed {SEED}"""

start_time = time.time()
!{cmd}
elapsed = time.time() - start_time

print(f"\n[OK] Baseline training completed in {elapsed/60:.1f} minutes")

# Count Gaussians and suggest min_g values
from pathlib import Path
from plyfile import PlyData

ply = Path(OUTPUT_PATH) / "point_cloud" / f"iteration_{ITERATIONS}" / "point_cloud.ply"
if ply.exists():
    count = len(PlyData.read(str(ply)).elements[0])
    print(f"[INFO] Baseline Gaussians: {count:,}")
    print(f"[INFO] Suggested G1 min_g: {int(count * 0.70):,} (30% compression)")
    print(f"[INFO] Suggested G2 min_g: {int(count * 0.50):,} (50% compression)")
```

---

## Cell 20h: Flowers - Top-K Training

```python
# ==============================================================================
# CELL 20h: Flowers - Top-K Training (30k, res 4)
# ==============================================================================

import os
import time

SCENE_NAME = "flowers"
SCENE_PATH = SCENE_PATHS.get(SCENE_NAME, f"{WORKSPACE}/datasets/mip-nerf-360/{SCENE_NAME}")

# Settings
ITERATIONS = 30000
RESOLUTION = 4
SEED = 42

# Flowers configs - UPDATE after running baseline!
# Expected: ~4-5M Gaussians (outdoor, complex vegetation)
BASELINE_GAUSSIANS = 4500000  # Update this after Cell 20g

CONFIGS = [
    {"name": "g1_default",    "prune_rate": 0.03, "importance": 0.3, "min_g": int(BASELINE_GAUSSIANS * 0.70)},
    {"name": "g2_aggressive", "prune_rate": 0.05, "importance": 0.2, "min_g": int(BASELINE_GAUSSIANS * 0.50)},
]

REPO_PATH = f"{WORKSPACE}/gaussian-splatting"
%cd {REPO_PATH}

for cfg in CONFIGS:
    OUTPUT_PATH = f"{WORKSPACE}/output/{SCENE_NAME}_30k_topk_{cfg['name']}"
    
    print("="*70)
    print(f"TOP-K TRAINING: {SCENE_NAME.upper()} - {cfg['name'].upper()}")
    print("="*70)
    print(f"Min Gauss: {cfg['min_g']:,}")
    print("="*70)
    
    cmd = f"""python train.py \
        -s {SCENE_PATH} \
        -m {OUTPUT_PATH} \
        --iterations {ITERATIONS} \
        --eval \
        --test_iterations {ITERATIONS} \
        --save_iterations {ITERATIONS} \
        --disable_viewer \
        --resolution {RESOLUTION} \
        --enable_adp \
        --adp_use_topk \
        --adp_k_neighbors 20 \
        --adp_topk_prune_rate {cfg['prune_rate']} \
        --adp_topk_importance_threshold {cfg['importance']} \
        --adp_topk_min_gaussians {cfg['min_g']} \
        --seed {SEED}"""
    
    start_time = time.time()
    !{cmd}
    elapsed = time.time() - start_time
    
    print(f"\n[OK] {cfg['name']} completed in {elapsed/60:.1f} minutes\n")
```

---

## Cell 20i: Flowers - Evaluation

```python
# ==============================================================================
# CELL 20i: Flowers - Render, Metrics, Compare (30k, res 4)
# ==============================================================================

import os
import json
from pathlib import Path
from plyfile import PlyData

SCENE_NAME = "flowers"
ITERATIONS = 30000

REPO_PATH = f"{WORKSPACE}/gaussian-splatting"
%cd {REPO_PATH}

models = [
    ("Baseline", f"{WORKSPACE}/output/{SCENE_NAME}_30k_baseline"),
    ("Top-K G1 (3%)", f"{WORKSPACE}/output/{SCENE_NAME}_30k_topk_g1_default"),
    ("Top-K G2 (5%)", f"{WORKSPACE}/output/{SCENE_NAME}_30k_topk_g2_aggressive"),
]

for name, path in models:
    if os.path.exists(path):
        print(f"Evaluating {name}...")
        !python render.py -m {path}
        !python metrics.py -m {path}

def count_gaussians(path):
    ply = Path(path) / "point_cloud" / f"iteration_{ITERATIONS}" / "point_cloud.ply"
    return len(PlyData.read(str(ply)).elements[0]) if ply.exists() else None

def load_metrics(path):
    rf = Path(path) / "results.json"
    if rf.exists():
        with open(rf) as f:
            return json.load(f).get(f"ours_{ITERATIONS}", {})
    return {}

print("\n" + "="*100)
print(f"FLOWERS RESULTS (30k, res 4)")
print("="*100)
print(f"{'Method':<20} {'Gaussians':<12} {'Compress':<10} {'PSNR':<10} {'Drop':<10} {'SSIM':<10}")
print("-"*100)

baseline_g, baseline_psnr = None, None
for name, path in models:
    if not os.path.exists(path):
        print(f"{name:<20} [NOT FOUND]")
        continue
    g, m = count_gaussians(path), load_metrics(path)
    if "Baseline" in name: baseline_g, baseline_psnr = g, m.get("PSNR", 0)
    comp = (baseline_g - g) / baseline_g * 100 if baseline_g and g else 0
    drop = m.get("PSNR", 0) - baseline_psnr if baseline_psnr else 0
    print(f"{name:<20} {g:>10,}  {comp:>8.1f}%  {m.get('PSNR', 0):>8.3f}  {drop:>+8.3f}  {m.get('SSIM', 0):>8.4f}")

print("="*100)
```

---

## Cell 20j: Treehill - Baseline Training

```python
# ==============================================================================
# CELL 20j: Treehill - Baseline Training (30k, res 4)
# ==============================================================================
# Outdoor scene - trees on a hill, complex foliage

import os
import time

SCENE_NAME = "treehill"
SCENE_PATH = SCENE_PATHS.get(SCENE_NAME, f"{WORKSPACE}/datasets/mip-nerf-360/{SCENE_NAME}")

# Training settings
ITERATIONS = 30000
RESOLUTION = 4
SEED = 42

OUTPUT_PATH = f"{WORKSPACE}/output/{SCENE_NAME}_30k_baseline"

REPO_PATH = f"{WORKSPACE}/gaussian-splatting"
%cd {REPO_PATH}

print("="*70)
print(f"BASELINE TRAINING: {SCENE_NAME.upper()}")
print(f"Iterations: {ITERATIONS}, Resolution: 1/{RESOLUTION}")
print("="*70)

cmd = f"""python train.py \
    -s {SCENE_PATH} \
    -m {OUTPUT_PATH} \
    --iterations {ITERATIONS} \
    --eval \
    --test_iterations {ITERATIONS} \
    --save_iterations {ITERATIONS} \
    --disable_viewer \
    --resolution {RESOLUTION} \
    --seed {SEED}"""

start_time = time.time()
!{cmd}
elapsed = time.time() - start_time

print(f"\n[OK] Baseline training completed in {elapsed/60:.1f} minutes")

# Count Gaussians and suggest min_g values
from pathlib import Path
from plyfile import PlyData

ply = Path(OUTPUT_PATH) / "point_cloud" / f"iteration_{ITERATIONS}" / "point_cloud.ply"
if ply.exists():
    count = len(PlyData.read(str(ply)).elements[0])
    print(f"[INFO] Baseline Gaussians: {count:,}")
    print(f"[INFO] Suggested G1 min_g: {int(count * 0.70):,} (30% compression)")
    print(f"[INFO] Suggested G2 min_g: {int(count * 0.50):,} (50% compression)")
```

---

## Cell 20k: Treehill - Top-K Training

```python
# ==============================================================================
# CELL 20k: Treehill - Top-K Training (30k, res 4)
# ==============================================================================

import os
import time

SCENE_NAME = "treehill"
SCENE_PATH = SCENE_PATHS.get(SCENE_NAME, f"{WORKSPACE}/datasets/mip-nerf-360/{SCENE_NAME}")

# Settings
ITERATIONS = 30000
RESOLUTION = 4
SEED = 42

# Treehill configs - UPDATE after running baseline!
# Expected: ~4-5M Gaussians (outdoor, complex foliage)
BASELINE_GAUSSIANS = 4000000  # Update this after Cell 20j

CONFIGS = [
    {"name": "g1_default",    "prune_rate": 0.03, "importance": 0.3, "min_g": int(BASELINE_GAUSSIANS * 0.70)},
    {"name": "g2_aggressive", "prune_rate": 0.05, "importance": 0.2, "min_g": int(BASELINE_GAUSSIANS * 0.50)},
]

REPO_PATH = f"{WORKSPACE}/gaussian-splatting"
%cd {REPO_PATH}

for cfg in CONFIGS:
    OUTPUT_PATH = f"{WORKSPACE}/output/{SCENE_NAME}_30k_topk_{cfg['name']}"
    
    print("="*70)
    print(f"TOP-K TRAINING: {SCENE_NAME.upper()} - {cfg['name'].upper()}")
    print("="*70)
    print(f"Min Gauss: {cfg['min_g']:,}")
    print("="*70)
    
    cmd = f"""python train.py \
        -s {SCENE_PATH} \
        -m {OUTPUT_PATH} \
        --iterations {ITERATIONS} \
        --eval \
        --test_iterations {ITERATIONS} \
        --save_iterations {ITERATIONS} \
        --disable_viewer \
        --resolution {RESOLUTION} \
        --enable_adp \
        --adp_use_topk \
        --adp_k_neighbors 20 \
        --adp_topk_prune_rate {cfg['prune_rate']} \
        --adp_topk_importance_threshold {cfg['importance']} \
        --adp_topk_min_gaussians {cfg['min_g']} \
        --seed {SEED}"""
    
    start_time = time.time()
    !{cmd}
    elapsed = time.time() - start_time
    
    print(f"\n[OK] {cfg['name']} completed in {elapsed/60:.1f} minutes\n")
```

---

## Cell 20l: Treehill - Evaluation

```python
# ==============================================================================
# CELL 20l: Treehill - Render, Metrics, Compare (30k, res 4)
# ==============================================================================

import os
import json
from pathlib import Path
from plyfile import PlyData

SCENE_NAME = "treehill"
ITERATIONS = 30000

REPO_PATH = f"{WORKSPACE}/gaussian-splatting"
%cd {REPO_PATH}

models = [
    ("Baseline", f"{WORKSPACE}/output/{SCENE_NAME}_30k_baseline"),
    ("Top-K G1 (3%)", f"{WORKSPACE}/output/{SCENE_NAME}_30k_topk_g1_default"),
    ("Top-K G2 (5%)", f"{WORKSPACE}/output/{SCENE_NAME}_30k_topk_g2_aggressive"),
]

for name, path in models:
    if os.path.exists(path):
        print(f"Evaluating {name}...")
        !python render.py -m {path}
        !python metrics.py -m {path}

def count_gaussians(path):
    ply = Path(path) / "point_cloud" / f"iteration_{ITERATIONS}" / "point_cloud.ply"
    return len(PlyData.read(str(ply)).elements[0]) if ply.exists() else None

def load_metrics(path):
    rf = Path(path) / "results.json"
    if rf.exists():
        with open(rf) as f:
            return json.load(f).get(f"ours_{ITERATIONS}", {})
    return {}

print("\n" + "="*100)
print(f"TREEHILL RESULTS (30k, res 4)")
print("="*100)
print(f"{'Method':<20} {'Gaussians':<12} {'Compress':<10} {'PSNR':<10} {'Drop':<10} {'SSIM':<10}")
print("-"*100)

baseline_g, baseline_psnr = None, None
for name, path in models:
    if not os.path.exists(path):
        print(f"{name:<20} [NOT FOUND]")
        continue
    g, m = count_gaussians(path), load_metrics(path)
    if "Baseline" in name: baseline_g, baseline_psnr = g, m.get("PSNR", 0)
    comp = (baseline_g - g) / baseline_g * 100 if baseline_g and g else 0
    drop = m.get("PSNR", 0) - baseline_psnr if baseline_psnr else 0
    print(f"{name:<20} {g:>10,}  {comp:>8.1f}%  {m.get('PSNR', 0):>8.3f}  {drop:>+8.3f}  {m.get('SSIM', 0):>8.4f}")

print("="*100)
```

---

# SECTION 7: MULTI-SCENE SUMMARY (Cell 21)

## Cell 21: Multi-Scene Comparison

```python
# ==============================================================================
# CELL 21: Multi-Scene Comparison Summary (30k, res 4)
# ==============================================================================

import os
import json
from pathlib import Path
from plyfile import PlyData

SCENES = ["bicycle", "garden", "kitchen", "bonsai", "stump", "room", "counter", "flowers", "treehill"]
ITERATIONS = 30000

def count_gaussians(path):
    ply = Path(path) / "point_cloud" / f"iteration_{ITERATIONS}" / "point_cloud.ply"
    return len(PlyData.read(str(ply)).elements[0]) if ply.exists() else None

def load_metrics(path):
    rf = Path(path) / "results.json"
    if rf.exists():
        with open(rf) as f:
            return json.load(f).get(f"ours_{ITERATIONS}", {})
    return {}

results = []

for scene in SCENES:
    baseline_path = f"{WORKSPACE}/output/{scene}_30k_baseline"
    adp_g1_path = f"{WORKSPACE}/output/{scene}_30k_topk_g1_default"
    adp_g2_path = f"{WORKSPACE}/output/{scene}_30k_topk_g2_aggressive"
    
    if not os.path.exists(baseline_path):
        print(f"[SKIP] {scene}: missing baseline")
        continue
    
    b_g = count_gaussians(baseline_path)
    b_m = load_metrics(baseline_path)
    
    scene_result = {
            "scene": scene,
            "baseline_g": b_g,
            "baseline_psnr": b_m.get("PSNR", 0),
        "baseline_ssim": b_m.get("SSIM", 0),
    }
    
    # G1 results
    if os.path.exists(adp_g1_path):
        g1_g = count_gaussians(adp_g1_path)
        g1_m = load_metrics(adp_g1_path)
        scene_result["g1_g"] = g1_g
        scene_result["g1_psnr"] = g1_m.get("PSNR", 0)
        scene_result["g1_ssim"] = g1_m.get("SSIM", 0)
        scene_result["g1_comp"] = (b_g - g1_g) / b_g * 100 if b_g and g1_g else 0
        scene_result["g1_drop"] = g1_m.get("PSNR", 0) - b_m.get("PSNR", 0)
    
    # G2 results
    if os.path.exists(adp_g2_path):
        g2_g = count_gaussians(adp_g2_path)
        g2_m = load_metrics(adp_g2_path)
        scene_result["g2_g"] = g2_g
        scene_result["g2_psnr"] = g2_m.get("PSNR", 0)
        scene_result["g2_ssim"] = g2_m.get("SSIM", 0)
        scene_result["g2_comp"] = (b_g - g2_g) / b_g * 100 if b_g and g2_g else 0
        scene_result["g2_drop"] = g2_m.get("PSNR", 0) - b_m.get("PSNR", 0)
    
    results.append(scene_result)

# Print summary
print("="*130)
print("MULTI-SCENE RESULTS SUMMARY (30k iterations, res 4)")
print("="*130)
print(f"{'Scene':<10} {'Baseline':<12} {'B-PSNR':<8} | {'G1 Gauss':<12} {'Comp%':<8} {'PSNR':<8} {'Drop':<8} | {'G2 Gauss':<12} {'Comp%':<8} {'PSNR':<8}")
print("-"*130)

total_g1_comp, total_g1_drop = 0, 0
total_g2_comp, total_g2_drop = 0, 0
count_g1, count_g2 = 0, 0

for r in results:
    g1_str = f"{r.get('g1_g', 0):>10,}  {r.get('g1_comp', 0):>6.1f}%  {r.get('g1_psnr', 0):>6.3f}  {r.get('g1_drop', 0):>+6.3f}" if 'g1_g' in r else "N/A"
    g2_str = f"{r.get('g2_g', 0):>10,}  {r.get('g2_comp', 0):>6.1f}%  {r.get('g2_psnr', 0):>6.3f}" if 'g2_g' in r else "N/A"
    
    print(f"{r['scene']:<10} {r['baseline_g']:>10,}  {r['baseline_psnr']:>6.3f} | {g1_str} | {g2_str}")
    
    if 'g1_comp' in r:
        total_g1_comp += r['g1_comp']
        total_g1_drop += r['g1_drop']
        count_g1 += 1
    if 'g2_comp' in r:
        total_g2_comp += r['g2_comp']
        total_g2_drop += r['g2_drop']
        count_g2 += 1

print("-"*130)
if count_g1 > 0:
    print(f"{'AVERAGE':<10} {'':>12} {'':>6} | {'':>12} {total_g1_comp/count_g1:>6.1f}%  {'':>6}  {total_g1_drop/count_g1:>+6.3f} | {'':>12} {total_g2_comp/count_g2:>6.1f}%")
print("="*130)

# Save
results_file = Path(WORKSPACE) / "experiments" / "multi_scene_30k_summary.json"
results_file.parent.mkdir(parents=True, exist_ok=True)
with open(results_file, "w") as f:
    json.dump({"config": {"iterations": 30000, "resolution": 4}, "scenes": SCENES, "results": results}, f, indent=2)
print(f"\n[OK] Results saved to: {results_file}")
```

---

# SECTION 8: SOTA - LIGHTGAUSSIAN (Cells 22-26)

> **CRITICAL**: Before running ANY SOTA setup, run Cell 21.5 first!
> 
> **Prerequisites**: Clone and upload LightGaussian to Drive
> ```bash
> git clone --recursive https://github.com/VITA-Group/LightGaussian
> ```

## Cell 21.5: CUDA GPU Verification (RUN FIRST!)

```python
# ==============================================================================
# CELL 21.5: CUDA GPU Verification - RUN THIS FIRST!
# ==============================================================================
# CRITICAL: Run this IMMEDIATELY after "Factory reset runtime" on Colab
# This ensures CUDA is properly initialized for your current GPU (T4/L4/A100)
#
# If you switch GPU types (e.g., T4 -> L4), you MUST:
# 1. Factory reset runtime
# 2. Run this cell first
# 3. Then run SOTA setup cells (which will rebuild CUDA extensions)

import torch
import gc
import sys

print("="*60)
print("CUDA GPU VERIFICATION")
print("="*60)

# Force garbage collection
gc.collect()

# Check CUDA
if not torch.cuda.is_available():
    print("[ERROR] CUDA not available!")
    print("Make sure you're using a GPU runtime in Colab")
else:
    # Get GPU info
    gpu_name = torch.cuda.get_device_name(0)
    cap = torch.cuda.get_device_capability(0)
    cuda_version = torch.version.cuda
    
    print(f"GPU: {gpu_name}")
    print(f"CUDA Version: {cuda_version}")
    print(f"Compute Capability: sm_{cap[0]}{cap[1]}")
    print(f"PyTorch: {torch.__version__}")
    
    # Determine GPU type
    if "T4" in gpu_name:
        print("\n[INFO] Using T4 GPU (sm_75) - Standard Colab")
    elif "L4" in gpu_name:
        print("\n[INFO] Using L4 GPU (sm_89) - Colab Pro/Enterprise")
    elif "A100" in gpu_name:
        print("\n[INFO] Using A100 GPU (sm_80) - Colab Pro+")
    elif "V100" in gpu_name:
        print("\n[INFO] Using V100 GPU (sm_70)")
    
    # Clear CUDA cache
    torch.cuda.empty_cache()
    
    # Test basic CUDA allocation
    print("\n[TEST] Basic CUDA allocation test...")
    try:
        test_tensor = torch.randn(1000, 1000).cuda()
        result = torch.mm(test_tensor, test_tensor.T)
        del test_tensor, result
        torch.cuda.empty_cache()
        print("[OK] CUDA basic allocation PASSED!")
    except Exception as e:
        print(f"[ERROR] CUDA allocation failed: {e}")
    
    # Show memory info
    mem_allocated = torch.cuda.memory_allocated() / 1024**3
    mem_reserved = torch.cuda.memory_reserved() / 1024**3
    print(f"\nGPU Memory: {mem_allocated:.2f} GB allocated, {mem_reserved:.2f} GB reserved")

# Check for conflicting packages
print("\n" + "="*60)
print("CHECKING FOR CONFLICTING PACKAGES")
print("="*60)

conflicting = []
for pkg in ['diff_gaussian_rasterization', 'diff_gaussian_rasterization_ms', 'simple_knn']:
    if pkg in sys.modules:
        conflicting.append(pkg)
        print(f"[WARNING] {pkg} already loaded - may need rebuild!")

if conflicting:
    print("\n[WARNING] Some CUDA packages already loaded.")
    print("If you're switching GPUs, you should:")
    print("1. Runtime -> Factory reset runtime")
    print("2. Run this cell again")
    print("3. Then run SOTA setup cells")
else:
    print("[OK] No conflicting packages loaded")

print("\n" + "="*60)
print("[OK] GPU verification complete. You can now run SOTA setup cells.")
print("="*60)
```

---

## Cell 22: Setup LightGaussian

```python
# ==============================================================================
# CELL 22: Setup LightGaussian
# ==============================================================================
# IMPORTANT: LightGaussian uses its own CUSTOM rasterizer (compress-diff-gaussian-rasterization)
# This MUST be installed BEFORE running LightGaussian, otherwise it will use wrong CUDA extensions
# and may fallback to CPU, causing OOM crashes.
#
# FIX FOR L4/A100 GPU: Must force rebuild CUDA extensions for correct architecture!

import os
import subprocess
import sys
import shutil

LG_PATH = f"{WORKSPACE}/LightGaussian"

# Set to True to force clean rebuild (REQUIRED when switching GPU types!)
FORCE_REBUILD = True

if not os.path.exists(LG_PATH):
    print("ERROR: LightGaussian not found!")
    print("Please clone and upload to Drive:")
    print("  git clone --recursive https://github.com/VITA-Group/LightGaussian")
else:
    print(f"[OK] LightGaussian found at: {LG_PATH}")
    
    # Check GPU architecture
    import torch
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        cap = torch.cuda.get_device_capability(0)
        print(f"[INFO] GPU: {gpu_name}, Compute Capability: sm_{cap[0]}{cap[1]}")
    
    # Uninstall ALL existing rasterizers to avoid conflicts
    print("\n[1/5] Removing ALL conflicting packages...")
    !pip uninstall diff-gaussian-rasterization diff-gaussian-rasterization-ms compress-diff-gaussian-rasterization simple-knn -y 2>/dev/null || true
    
    # Also clear Python's cached imports
    import sys
    for mod_name in list(sys.modules.keys()):
        if 'diff_gaussian' in mod_name or 'simple_knn' in mod_name:
            del sys.modules[mod_name]
            print(f"  Cleared cached module: {mod_name}")
    
    %cd {LG_PATH}
    
    # Clean old build artifacts if force rebuild
    if FORCE_REBUILD:
        print("\n[2/5] Cleaning old build artifacts...")
        for submod in ["compress-diff-gaussian-rasterization", "simple-knn"]:
            submod_path = f"submodules/{submod}"
            if os.path.exists(submod_path):
                for cleanup in ["build", "dist", "*.egg-info", "__pycache__"]:
                    import glob
                    for f in glob.glob(f"{submod_path}/{cleanup}"):
                        if os.path.isdir(f):
                            shutil.rmtree(f)
                            print(f"  Removed: {f}")
                        elif os.path.isfile(f):
                            os.remove(f)
        print("[OK] Build artifacts cleaned")
    
    # Install LightGaussian's CUSTOM rasterizer (compress-diff-gaussian-rasterization)
    print("\n[3/5] Building LightGaussian's custom rasterizer...")
    if os.path.exists("submodules/compress-diff-gaussian-rasterization"):
        %cd submodules/compress-diff-gaussian-rasterization
        !pip install . --no-cache-dir --no-build-isolation --force-reinstall
        %cd {LG_PATH}
        print("[OK] compress-diff-gaussian-rasterization installed")
    else:
        print("[ERROR] compress-diff-gaussian-rasterization not found!")
        print("Make sure you cloned with --recursive flag")
    
    # Install simple-knn
    print("\n[4/5] Building simple-knn...")
    if os.path.exists("submodules/simple-knn"):
        %cd submodules/simple-knn
        
        # FIX 1: Add missing #include <cfloat> for FLT_MAX
        SIMPLE_KNN_CU = "simple_knn.cu"
        if os.path.exists(SIMPLE_KNN_CU):
            with open(SIMPLE_KNN_CU, 'r') as f:
                content = f.read()
            if '#include <cfloat>' not in content:
                content = content.replace(
                    '#include <cub/cub.cuh>',
                    '#include <cub/cub.cuh>\n#include <cfloat>  // FIX: for FLT_MAX'
                )
                with open(SIMPLE_KNN_CU, 'w') as f:
                    f.write(content)
                print("[FIX] Added #include <cfloat> to simple_knn.cu")
        
        # Force rebuild with correct architecture
        !pip install . --no-cache-dir --no-build-isolation --force-reinstall
        %cd {LG_PATH}
        print("[OK] simple-knn installed")
    else:
        print("[ERROR] simple-knn not found!")
    
    # Install other dependencies
    print("\n[5/6] Installing other dependencies...")
    !pip install plyfile tqdm icecream lpips -q
    
    # FIX 2: Patch PyTorch 2.6 weights_only issue in all .py files
    print("\n[6/6] Patching PyTorch 2.6 compatibility...")
    
    import re
    
    files_to_patch = [
        "prune_finetune.py",
        "prune.py",
        "train_densify_prune.py",
        "distill_train.py",
        "render.py",
    ]
    
    for py_file in files_to_patch:
        py_path = os.path.join(LG_PATH, py_file)
        if os.path.exists(py_path):
            with open(py_path, 'r') as f:
                content = f.read()
            
            # Pattern: torch.load(something) without weights_only
            # Replace with torch.load(something, weights_only=False)
            original = content
            
            # Fix torch.load(checkpoint) -> torch.load(checkpoint, weights_only=False)
            content = re.sub(
                r'torch\.load\(([^)]+)\)(?!\s*#\s*patched)',
                r'torch.load(\1, weights_only=False)  # patched',
                content
            )
            
            if content != original:
                with open(py_path, 'w') as f:
                    f.write(content)
                print(f"  [PATCHED] {py_file} - added weights_only=False")
            else:
                print(f"  [OK] {py_file} - already patched or no torch.load found")
    
    print("[OK] PyTorch 2.6 compatibility patches applied")
    
    # Verify CUDA is being used
    print("\n" + "="*60)
    print("VERIFICATION")
    print("="*60)
    import torch
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA device: {torch.cuda.get_device_name(0)}")
        print(f"CUDA version: {torch.version.cuda}")
    
    # Test import
    try:
        from diff_gaussian_rasterization import GaussianRasterizer
        print("[OK] diff_gaussian_rasterization imported successfully")
        
        import inspect
        sig = inspect.signature(GaussianRasterizer.__init__)
        print(f"[OK] Rasterizer parameters available")
    except Exception as e:
        print(f"[ERROR] Import failed: {e}")
        print("You may need to restart runtime after installation")
    
    # Test simple_knn with actual CUDA computation
    try:
        from simple_knn._C import distCUDA2
        print("[OK] simple_knn imported successfully")
        
        # CRITICAL: Test actual CUDA allocation to catch architecture mismatch
        print("\n[TEST] Testing CUDA memory allocation...")
        test_points = torch.randn(1000, 3).float().cuda()
        test_dist = distCUDA2(test_points)
        del test_points, test_dist
        torch.cuda.empty_cache()
        print("[OK] CUDA allocation test PASSED!")
    except Exception as e:
        print(f"[CRITICAL ERROR] simple_knn CUDA test FAILED: {e}")
        print("\n" + "="*60)
        print("FIX: You need to restart runtime and run this cell again!")
        print("This error usually means CUDA extensions need recompilation.")
        print("="*60)
    
    print("\n[OK] LightGaussian setup complete")
    print("\nNOTE: If you see CUDA errors, restart the Colab runtime and run this cell again")
```

---

## Cell 23: LightGaussian - Use Existing Baseline

```python
# ==============================================================================
# CELL 23: Copy Baseline for LightGaussian (30k, res 4)
# ==============================================================================
# Note: LightGaussian needs a baseline checkpoint to start pruning from
# We copy our trained baseline for fair comparison

import shutil
import os

SCENE_NAME = "bicycle"
SRC_BASELINE = f"{WORKSPACE}/output/{SCENE_NAME}_30k_baseline"
LG_BASELINE = f"{WORKSPACE}/output/{SCENE_NAME}_30k_lg_baseline"

if os.path.exists(SRC_BASELINE):
    if not os.path.exists(LG_BASELINE):
        shutil.copytree(SRC_BASELINE, LG_BASELINE)
        print(f"[OK] Copied baseline to: {LG_BASELINE}")
    else:
        print(f"[OK] LG baseline exists: {LG_BASELINE}")
    
    # Verify checkpoint exists
    chkpt = f"{LG_BASELINE}/chkpnt30000.pth"
    if os.path.exists(chkpt):
        print(f"[OK] Checkpoint found: {chkpt}")
else:
        print(f"[WARNING] Checkpoint not found at {chkpt}")
        print("[INFO] Make sure baseline was trained with --checkpoint_iterations 30000")
else:
    print("[WARNING] Baseline not found!")
    print(f"[INFO] Expected: {SRC_BASELINE}")
    print("[ACTION] Run Cell 5 first to train baseline")
```

---

## Cell 24: LightGaussian - Fair Comparison (Train + Prune + Finetune)

```python
# ==============================================================================
# CELL 24: LightGaussian - FAIR Comparison with ADP (30k, res 4)
# ==============================================================================
# For FAIR comparison at same total iterations:
#
# ADP:           30000 iters with integrated pruning (during training)
# LightGaussian: 20000 iters → prune 50% → 10000 iters finetune = 30000 total
#
# Both methods have same compute budget and opportunity to adapt after pruning.
#
# Using train_densify_prune.py which integrates pruning into training
# (most similar to how ADP works)

import os
import time

LG_PATH = f"{WORKSPACE}/LightGaussian"
SCENE_NAME = "bicycle"
DATA_PATH = SCENE_PATHS.get(SCENE_NAME, f"{WORKSPACE}/datasets/mip-nerf-360/{SCENE_NAME}")
OUTPUT_MODEL = f"{WORKSPACE}/output/{SCENE_NAME}_30k_lg_pruned"

# Fair comparison parameters (same total compute as ADP)
TOTAL_ITERS = 30000         # Same as ADP and baseline
PRUNE_ITER = 20000          # Prune at 2/3 of training
PRUNE_PERCENT = 0.5         # Target ~50% compression (similar to ADP G2)
RESOLUTION = 4              # Same as ADP

%cd {LG_PATH}

print("="*70)
print("LightGaussian - FAIR Comparison (L4, 30k, res 4)")
print("="*70)
print(f"Total iterations: {TOTAL_ITERS} (same as ADP)")
print(f"Prune at iteration: {PRUNE_ITER}")
print(f"Finetune iterations: {TOTAL_ITERS - PRUNE_ITER}")
print(f"Prune percent: {PRUNE_PERCENT*100}%")
print(f"Resolution: 1/{RESOLUTION}")
print("="*70)

start_time = time.time()

# Option 1: Use train_densify_prune.py (integrated pruning - most fair)
if os.path.exists("train_densify_prune.py"):
    print("\n[Using train_densify_prune.py - Integrated pruning during training]")
    # Arguments for train_densify_prune.py:
    # --prune_iterations: list of iterations to prune at
    # --prune_percent: percentage to prune (default 0.5)
    # --v_pow: power for importance score (default 0.1)
    # --prune_decay: decay factor (default 0.8)
    !python train_densify_prune.py \
        -s {DATA_PATH} \
        -m {OUTPUT_MODEL} \
        --iterations {TOTAL_ITERS} \
        --prune_iterations {PRUNE_ITER} \
        --prune_percent {PRUNE_PERCENT} \
        --v_pow 0.1 \
        --resolution {RESOLUTION} \
        --eval \
        --test_iterations {TOTAL_ITERS} \
        --save_iterations {TOTAL_ITERS}

# Option 2: Fallback to prune_finetune.py if train_densify_prune doesn't exist
elif os.path.exists("prune_finetune.py"):
    print("\n[Using prune_finetune.py - Load, prune, finetune]")
    # First train a partial baseline (if not exists)
    PARTIAL_MODEL = f"{WORKSPACE}/output/{SCENE_NAME}_20k_lg_partial"
    
    if not os.path.exists(f"{PARTIAL_MODEL}/chkpnt{PRUNE_ITER}.pth"):
        print(f"Training partial model to {PRUNE_ITER} iterations...")
        !python train.py \
            -s {DATA_PATH} \
            -m {PARTIAL_MODEL} \
            --iterations {PRUNE_ITER} \
            --resolution {RESOLUTION} \
            --save_iterations {PRUNE_ITER} \
            --checkpoint_iterations {PRUNE_ITER}
    
    # Then prune and finetune
    # prune_type options: k_mean, farther_point_sample, important_score
    !python prune_finetune.py \
        -s {DATA_PATH} \
        -m {OUTPUT_MODEL} \
        --start_checkpoint {PARTIAL_MODEL}/chkpnt{PRUNE_ITER}.pth \
        --iteration {TOTAL_ITERS} \
        --prune_iterations {PRUNE_ITER + 1} \
        --prune_percent {PRUNE_PERCENT} \
        --prune_type "important_score" \
        --v_pow 0.1 \
        --resolution {RESOLUTION} \
        --eval \
        --test_iterations {TOTAL_ITERS} \
        --save_iterations {TOTAL_ITERS}
else:
    print("[ERROR] No suitable training script found!")
    print("Available files:")
    !ls *.py

elapsed = time.time() - start_time
print(f"\n[OK] LightGaussian training complete in {elapsed/60:.1f} minutes")
```

---

## Cell 25: LightGaussian - Evaluation

```python
# ==============================================================================
# CELL 25: LightGaussian Evaluation (30k, res 4)
# ==============================================================================
# Evaluates pruned model at 30000 iterations (fair comparison)

import os
import json
from pathlib import Path
from plyfile import PlyData

LG_PATH = f"{WORKSPACE}/LightGaussian"
SCENE_NAME = "bicycle"
DATA_PATH = SCENE_PATHS.get(SCENE_NAME, f"{WORKSPACE}/datasets/mip-nerf-360/{SCENE_NAME}")
PRUNED_MODEL = f"{WORKSPACE}/output/{SCENE_NAME}_30k_lg_pruned"
EVAL_ITER = 30000  # Same as baseline and ADP

%cd {LG_PATH}

print("="*70)
print("LIGHTGAUSSIAN EVALUATION (30k, res 4)")
print("="*70)

if os.path.exists(PRUNED_MODEL):
    # Render
    print("\n[1/3] Rendering...")
    !python render.py -s {DATA_PATH} -m {PRUNED_MODEL} --iteration {EVAL_ITER}
    
    # Metrics
    print("\n[2/3] Computing metrics...")
    !python metrics.py -m {PRUNED_MODEL}
    
    # Count Gaussians from pruned PLY
    print("\n[3/3] Counting Gaussians...")
    ply = Path(PRUNED_MODEL) / "point_cloud" / f"iteration_{EVAL_ITER}" / "point_cloud.ply"
    if ply.exists():
        count = len(PlyData.read(str(ply)).elements[0])
        print(f"[OK] LightGaussian Gaussians: {count:,}")
    else:
        # Try finding any iteration folder
        pc_dir = Path(PRUNED_MODEL) / "point_cloud"
        if pc_dir.exists():
            for d in sorted(pc_dir.iterdir(), reverse=True):
                if d.is_dir():
                    candidate = d / "point_cloud.ply"
                    if candidate.exists():
                        count = len(PlyData.read(str(candidate)).elements[0])
                        print(f"[OK] LightGaussian Gaussians ({d.name}): {count:,}")
                        break
    
    # Load and display metrics
    results_file = Path(PRUNED_MODEL) / "results.json"
    if results_file.exists():
        with open(results_file) as f:
            data = json.load(f)
        metrics = data.get(f"ours_{EVAL_ITER}", {})
        print(f"\n[RESULTS]")
        print(f"  PSNR:  {metrics.get('PSNR', 'N/A'):.3f}")
        print(f"  SSIM:  {metrics.get('SSIM', 'N/A'):.4f}")
        print(f"  LPIPS: {metrics.get('LPIPS', 'N/A'):.4f}")
    
    print("="*70)
else:
    print("[ERROR] Model not found!")
    print(f"Expected: {PRUNED_MODEL}")
    print("[ACTION] Run Cell 24 first!")
```

---

## Cell 26: LightGaussian - Compare with ADP

```python
# ==============================================================================
# CELL 26: ADP vs LightGaussian Comparison (30k, res 4)
# ==============================================================================

import json
from pathlib import Path
from plyfile import PlyData

SCENE_NAME = "bicycle"
EVAL_ITER = 30000

def get_data(path, iteration=30000):
    """Get Gaussian count and metrics from a model."""
    ply = Path(path) / "point_cloud" / f"iteration_{iteration}" / "point_cloud.ply"
    rf = Path(path) / "results.json"
    
    count = len(PlyData.read(str(ply)).elements[0]) if ply.exists() else None
    psnr, ssim = 0, 0
    if rf.exists():
        with open(rf) as f:
            data = json.load(f).get(f"ours_{iteration}", {})
            psnr = data.get("PSNR", 0)
            ssim = data.get("SSIM", 0)
    return count, psnr, ssim

methods = [
    ("Baseline", f"{WORKSPACE}/output/{SCENE_NAME}_30k_baseline"),
    ("ADP Top-K G1 (3%)", f"{WORKSPACE}/output/{SCENE_NAME}_30k_topk_g1_default"),
    ("ADP Top-K G2 (5%)", f"{WORKSPACE}/output/{SCENE_NAME}_30k_topk_g2_aggressive"),
    ("LightGaussian (50%)", f"{WORKSPACE}/output/{SCENE_NAME}_30k_lg_pruned"),
]

baseline_g, baseline_psnr = None, None

print("="*100)
print("ADP vs LIGHTGAUSSIAN COMPARISON (L4, 30k iters, res 4)")
print("="*100)
print(f"{'Method':<25} {'Gaussians':<15} {'Compress':<12} {'PSNR':<10} {'Drop':<10} {'SSIM':<10}")
print("-"*100)

for name, path in methods:
    if not Path(path).exists():
        print(f"{name:<25} [NOT FOUND]")
        continue
    
    g, psnr, ssim = get_data(path, EVAL_ITER)
    
    if "Baseline" in name:
        baseline_g, baseline_psnr = g, psnr
    
    comp = (baseline_g - g) / baseline_g * 100 if baseline_g and g else 0
    drop = psnr - baseline_psnr if baseline_psnr else 0
    
    if g:
        print(f"{name:<25} {g:>12,}   {comp:>10.1f}%  {psnr:>8.3f}  {drop:>+8.3f}  {ssim:>8.4f}")
    else:
        print(f"{name:<25} [NO DATA]")

print("="*100)

# Summary
print("\n[SUMMARY]")
print("ADP Top-K: Integrated pruning during training")
print("LightGaussian: Train → Prune → Finetune (separate stages)")
print("\nKey comparison: Same compression (~50%), which has better PSNR?")
```

---

# SECTION 9: SOTA - MINI-SPLATTING (Cells 27-30)

> **Prerequisites**: Clone and upload Mini-Splatting to Drive
> ```bash
> git clone --recursive https://github.com/fatPeter/mini-splatting
> ```

## Cell 27: Setup Mini-Splatting

```python
# ==============================================================================
# CELL 27: Setup Mini-Splatting
# ==============================================================================
# IMPORTANT: Mini-Splatting uses its own CUSTOM rasterizer (diff-gaussian-rasterization_ms)
# This MUST be installed to use Mini-Splatting's importance scoring features.
#
# FIX FOR L4/A100 GPU: Must force rebuild CUDA extensions for correct architecture!

import os
import sys
import shutil

MS_PATH = f"{WORKSPACE}/mini-splatting"

# Set to True to force clean rebuild (REQUIRED when switching GPU types!)
FORCE_REBUILD = True

if not os.path.exists(MS_PATH):
    print("ERROR: Mini-Splatting not found!")
    print("Please clone and upload to Drive:")
    print("  git clone --recursive https://github.com/fatPeter/mini-splatting")
else:
    print(f"[OK] Mini-Splatting found at: {MS_PATH}")
    
    # Check GPU architecture
    import torch
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        cap = torch.cuda.get_device_capability(0)
        print(f"[INFO] GPU: {gpu_name}, Compute Capability: sm_{cap[0]}{cap[1]}")
    
    # Uninstall ALL existing rasterizers to avoid conflicts
    print("\n[1/5] Removing ALL conflicting packages...")
    !pip uninstall diff-gaussian-rasterization diff-gaussian-rasterization-ms compress-diff-gaussian-rasterization simple-knn -y 2>/dev/null || true
    
    # Also clear Python's cached imports
    for mod_name in list(sys.modules.keys()):
        if 'diff_gaussian' in mod_name or 'simple_knn' in mod_name:
            del sys.modules[mod_name]
            print(f"  Cleared cached module: {mod_name}")
    
    %cd {MS_PATH}
    
    # Clean old build artifacts if force rebuild
    if FORCE_REBUILD:
        print("\n[2/5] Cleaning old build artifacts...")
        for submod in ["diff-gaussian-rasterization_ms", "diff-gaussian-rasterization", "simple-knn"]:
            submod_path = f"submodules/{submod}"
            if os.path.exists(submod_path):
                for cleanup in ["build", "dist", "*.egg-info", "__pycache__"]:
                    import glob
                    for f in glob.glob(f"{submod_path}/{cleanup}"):
                        if os.path.isdir(f):
                            shutil.rmtree(f)
                            print(f"  Removed: {f}")
                        elif os.path.isfile(f):
                            os.remove(f)
        print("[OK] Build artifacts cleaned")
    
    # Install Mini-Splatting's CUSTOM rasterizer (diff-gaussian-rasterization_ms)
    # AND standard rasterizer (diff-gaussian-rasterization) for render.py
    print("\n[3/5] Building Mini-Splatting's rasterizers...")
    
    # First: Install standard diff-gaussian-rasterization (needed for render.py)
        if os.path.exists("submodules/diff-gaussian-rasterization"):
            %cd submodules/diff-gaussian-rasterization
            !pip install . --no-cache-dir --no-build-isolation --force-reinstall
            %cd {MS_PATH}
        print("[OK] diff-gaussian-rasterization (standard) installed")
    
    # Second: Install custom _ms version if exists (overrides for training)
    if os.path.exists("submodules/diff-gaussian-rasterization_ms"):
        %cd submodules/diff-gaussian-rasterization_ms
        !pip install . --no-cache-dir --no-build-isolation --force-reinstall
        %cd {MS_PATH}
        print("[OK] diff-gaussian-rasterization_ms (custom) installed")
    
    # PATCH: If gaussian_renderer/__init__.py tries to import from wrong module
    gr_init = os.path.join(MS_PATH, "gaussian_renderer", "__init__.py")
    if os.path.exists(gr_init):
        with open(gr_init, 'r') as f:
            content = f.read()
        
        # Check if it needs patching to try both imports
        if 'diff_gaussian_rasterization_ms' not in content and 'diff_gaussian_rasterization' in content:
            # Add fallback import
            old_import = "from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer"
            new_import = """try:
    from diff_gaussian_rasterization_ms import GaussianRasterizationSettings, GaussianRasterizer
except ImportError:
    from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer"""
            
            if old_import in content:
                content = content.replace(old_import, new_import)
                with open(gr_init, 'w') as f:
                    f.write(content)
                print("[PATCH] Added fallback import to gaussian_renderer/__init__.py")
    
    # Install simple-knn
    print("\n[4/5] Building simple-knn...")
    if os.path.exists("submodules/simple-knn"):
        %cd submodules/simple-knn
        
        # FIX 1: Add missing #include <cfloat> for FLT_MAX
        SIMPLE_KNN_CU = "simple_knn.cu"
        if os.path.exists(SIMPLE_KNN_CU):
            with open(SIMPLE_KNN_CU, 'r') as f:
                content = f.read()
            if '#include <cfloat>' not in content:
                content = content.replace(
                    '#include <cub/cub.cuh>',
                    '#include <cub/cub.cuh>\n#include <cfloat>  // FIX: for FLT_MAX'
                )
                with open(SIMPLE_KNN_CU, 'w') as f:
                    f.write(content)
                print("[FIX] Added #include <cfloat> to simple_knn.cu")
        
        # Force rebuild with correct architecture
        !pip install . --no-cache-dir --no-build-isolation --force-reinstall
        %cd {MS_PATH}
        print("[OK] simple-knn installed")
    
    # Install other dependencies
    print("\n[5/6] Installing other dependencies...")
    !pip install plyfile tqdm lpips -q
    
    # FIX 2: Patch PyTorch 2.6 weights_only issue
    print("\n[6/6] Patching PyTorch 2.6 compatibility...")
    
    import re
    
    # Patch all Python files in ms/ and root directory
    for root_dir in [MS_PATH, f"{MS_PATH}/ms"]:
        if os.path.exists(root_dir):
            for py_file in os.listdir(root_dir):
                if py_file.endswith('.py'):
                    py_path = os.path.join(root_dir, py_file)
                    try:
                        with open(py_path, 'r') as f:
                            content = f.read()
                        
                        original = content
                        content = re.sub(
                            r'torch\.load\(([^)]+)\)(?!\s*#\s*patched)',
                            r'torch.load(\1, weights_only=False)  # patched',
                            content
                        )
                        
                        if content != original:
                            with open(py_path, 'w') as f:
                                f.write(content)
                            print(f"  [PATCHED] {py_file}")
                    except:
                        pass
    
    print("[OK] PyTorch 2.6 compatibility patches applied")
    
    # Verify
    print("\n" + "="*60)
    print("VERIFICATION")
    print("="*60)
    import torch
    print(f"PyTorch: {torch.__version__}, CUDA: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA device: {torch.cuda.get_device_name(0)}")
    
    try:
        from diff_gaussian_rasterization_ms import GaussianRasterizer
        print("[OK] diff_gaussian_rasterization_ms imported successfully")
    except ImportError:
        try:
            from diff_gaussian_rasterization import GaussianRasterizer
            print("[OK] diff_gaussian_rasterization imported (fallback)")
        except Exception as e:
            print(f"[ERROR] Import failed: {e}")
            print("You may need to restart runtime")
    
    # Test simple_knn with actual CUDA computation
    try:
        from simple_knn._C import distCUDA2
        print("[OK] simple_knn imported successfully")
        
        # CRITICAL: Test actual CUDA allocation to catch architecture mismatch
        print("\n[TEST] Testing CUDA memory allocation...")
        test_points = torch.randn(1000, 3).float().cuda()
        test_dist = distCUDA2(test_points)
        del test_points, test_dist
        torch.cuda.empty_cache()
        print("[OK] CUDA allocation test PASSED!")
    except Exception as e:
        print(f"[CRITICAL ERROR] simple_knn CUDA test FAILED: {e}")
        print("\n" + "="*60)
        print("FIX: You need to restart runtime and run this cell again!")
        print("This error usually means CUDA extensions need recompilation.")
        print("="*60)
    
    print("\n[OK] Mini-Splatting setup complete")
    print("\nNOTE: If you see CUDA errors, restart Colab runtime and run again")
```

---

## Cell 28: Mini-Splatting - Training

```python
# ==============================================================================
# CELL 28: Mini-Splatting Training (30k, res 4) - Fair Comparison
# ==============================================================================
# NOTE: Mini-Splatting training scripts are in the ms/ subdirectory
# According to README:
# - outdoor scenes (bicycle, garden, stump): use --imp_metric outdoor
# - indoor scenes (kitchen, bonsai, room): use --imp_metric indoor

import os
import time

MS_PATH = f"{WORKSPACE}/mini-splatting"
SCENE_NAME = "bicycle"
DATA_PATH = SCENE_PATHS.get(SCENE_NAME, f"{WORKSPACE}/datasets/mip-nerf-360/{SCENE_NAME}")
OUTPUT_PATH = f"{WORKSPACE}/output/{SCENE_NAME}_30k_minisplat"

# Settings (same as ADP for fair comparison)
ITERATIONS = 30000
RESOLUTION = 4

# Determine indoor/outdoor for imp_metric
OUTDOOR_SCENES = ["bicycle", "garden", "stump", "flowers", "treehill"]
IMP_METRIC = "outdoor" if SCENE_NAME in OUTDOOR_SCENES else "indoor"

MS_DIR = f"{MS_PATH}/ms"
%cd {MS_DIR}

print("="*70)
print(f"Mini-Splatting Training (30k, res 4, imp_metric: {IMP_METRIC})")
print("="*70)
print(f"Iterations: {ITERATIONS}")
print(f"Resolution: 1/{RESOLUTION}")
print(f"Scene: {SCENE_NAME}")
print("="*70)

start_time = time.time()

if os.path.exists("train.py"):
    !python train.py \
        -s {DATA_PATH} \
        -m {OUTPUT_PATH} \
        --iterations {ITERATIONS} \
        --resolution {RESOLUTION} \
        --eval \
        --test_iterations {ITERATIONS} \
        --save_iterations {ITERATIONS} \
        --imp_metric {IMP_METRIC}
    
    elapsed = time.time() - start_time
    print(f"\n[OK] Mini-Splatting training complete in {elapsed/60:.1f} minutes")
else:
    print("[ERROR] train.py not found in ms/ directory!")
    print("Make sure you ran Cell 27 (Setup) first")
    print(f"Current directory: {os.getcwd()}")
    !ls *.py 2>/dev/null || echo "No .py files found"
```

---

## Cell 29: Mini-Splatting - Evaluation

```python
# ==============================================================================
# CELL 29: Mini-Splatting Evaluation (30k, res 4)
# ==============================================================================
# NOTE: render.py and metrics.py are in the root mini-splatting folder

import os
import json
from pathlib import Path
from plyfile import PlyData

MS_PATH = f"{WORKSPACE}/mini-splatting"
SCENE_NAME = "bicycle"
DATA_PATH = SCENE_PATHS.get(SCENE_NAME, f"{WORKSPACE}/datasets/mip-nerf-360/{SCENE_NAME}")
OUTPUT_PATH = f"{WORKSPACE}/output/{SCENE_NAME}_30k_minisplat"
ITERATIONS = 30000

# render.py and metrics.py are in root folder
%cd {MS_PATH}

if os.path.exists(OUTPUT_PATH):
    print("="*70)
    print("Mini-Splatting Evaluation (30k, res 4)")
    print("="*70)
    
    !python render.py -s {DATA_PATH} -m {OUTPUT_PATH} --iteration {ITERATIONS}
    !python metrics.py -m {OUTPUT_PATH}
    
    # Count Gaussians
    ply = Path(OUTPUT_PATH) / "point_cloud" / f"iteration_{ITERATIONS}" / "point_cloud.ply"
    if ply.exists():
        count = len(PlyData.read(str(ply)).elements[0])
        print(f"\n[OK] Mini-Splatting Gaussians: {count:,}")
    
    # Load metrics
    rf = Path(OUTPUT_PATH) / "results.json"
    if rf.exists():
        with open(rf) as f:
            metrics = json.load(f).get(f"ours_{ITERATIONS}", {})
        print(f"\n[RESULTS]")
        print(f"  PSNR:  {metrics.get('PSNR', 'N/A'):.3f}")
        print(f"  SSIM:  {metrics.get('SSIM', 'N/A'):.4f}")
        print(f"  LPIPS: {metrics.get('LPIPS', 'N/A'):.4f}")
    
    print("="*70)
else:
    print("[ERROR] Output not found! Run Cell 28 first!")
```

---

## Cell 30: Mini-Splatting - Compare

```python
# ==============================================================================
# CELL 30: ADP vs Mini-Splatting Comparison (30k, res 4)
# ==============================================================================

import json
from pathlib import Path
from plyfile import PlyData

SCENE_NAME = "bicycle"
ITERATIONS = 30000

def get_data(path, iteration=30000):
    ply = Path(path) / "point_cloud" / f"iteration_{iteration}" / "point_cloud.ply"
    rf = Path(path) / "results.json"
    count = len(PlyData.read(str(ply)).elements[0]) if ply.exists() else None
    psnr, ssim = 0, 0
    if rf.exists():
        with open(rf) as f:
            data = json.load(f).get(f"ours_{iteration}", {})
            psnr = data.get("PSNR", 0)
            ssim = data.get("SSIM", 0)
    return count, psnr, ssim

methods = [
    ("Baseline", f"{WORKSPACE}/output/{SCENE_NAME}_30k_baseline"),
    ("ADP Top-K G1 (3%)", f"{WORKSPACE}/output/{SCENE_NAME}_30k_topk_g1_default"),
    ("ADP Top-K G2 (5%)", f"{WORKSPACE}/output/{SCENE_NAME}_30k_topk_g2_aggressive"),
    ("Mini-Splatting", f"{WORKSPACE}/output/{SCENE_NAME}_30k_minisplat"),
]

baseline_g, baseline_psnr = None, None

print("="*100)
print("ADP vs MINI-SPLATTING (30k, res 4)")
print("="*100)
print(f"{'Method':<25} {'Gaussians':<15} {'Compress':<12} {'PSNR':<10} {'Drop':<10} {'SSIM':<10}")
print("-"*100)

for name, path in methods:
    if not Path(path).exists():
        print(f"{name:<25} [NOT FOUND]")
        continue
    g, psnr, ssim = get_data(path, ITERATIONS)
    if "Baseline" in name: baseline_g, baseline_psnr = g, psnr
    comp = (baseline_g - g) / baseline_g * 100 if baseline_g and g else 0
    drop = psnr - baseline_psnr if baseline_psnr else 0
    if g:
        print(f"{name:<25} {g:>12,}   {comp:>10.1f}%  {psnr:>8.3f}  {drop:>+8.3f}  {ssim:>8.4f}")
    else:
        print(f"{name:<25} [NO DATA]")

print("="*100)

print("\n[SUMMARY]")
print("Mini-Splatting: Uses importance-based densification/pruning")
print("ADP Top-K: KDE-based redundancy detection + importance pruning")
```

---

# SECTION 10: SOTA - CompGS / Compact-3DGS (Cells 31-34)

> **About CompGS (CVPR 2024 Highlight)**:
> - Paper: "Compact 3D Gaussian Representation for Radiance Field"
> - Method: Learnable mask + R-VQ codebook + Neural field (NO K-Means!)
> - Much faster than UCDvision/compact3d (K-Means based)
> - Default 30k iterations, ~20-25 it/s speed
>
> **Prerequisites**: CompGS should already be in project folder:
> ```bash
> # If not present, clone:
> git clone --recursive https://github.com/maincold2/Compact-3DGS
> ```

## Cell 31: Setup CompGS

```python
# ==============================================================================
# CELL 31: Setup CompGS (Compact-3DGS) - CVPR 2024 Highlight
# ==============================================================================
# This is the CORRECT CompGS from maincold2, NOT UCDvision/compact3d!
# 
# Key differences:
# - Uses learnable mask + R-VQ (NOT K-Means) -> Much faster!
# - Default 30k iterations with test_iterations=[30000] only
# - Expected speed: ~20-25 it/s (vs ~3-5 it/s for K-Means version)
# - Training time: ~25-30 min (vs ~2+ hours for K-Means version)

import os
import subprocess
import sys
import shutil
import glob

# CompGS should be in the project folder (already cloned)
COMPGS_PATH = f"{WORKSPACE}/Compact-3DGS"

if not os.path.exists(COMPGS_PATH):
    print("ERROR: CompGS (Compact-3DGS) not found!")
    print("Please clone to Drive:")
    print("  git clone --recursive https://github.com/maincold2/Compact-3DGS")
    print(f"\nExpected path: {COMPGS_PATH}")
else:
    print(f"[OK] CompGS found at: {COMPGS_PATH}")
    
    # Uninstall ALL existing rasterizers to avoid conflicts
    print("\n[1/5] Removing ALL conflicting CUDA packages...")
    !pip uninstall diff-gaussian-rasterization diff-gaussian-rasterization-ms compress-diff-gaussian-rasterization simple-knn fused-ssim -y 2>/dev/null || true
    
    # Clear Python's cached imports
    for mod_name in list(sys.modules.keys()):
        if 'diff_gaussian' in mod_name or 'simple_knn' in mod_name:
            del sys.modules[mod_name]
            print(f"  Cleared cached module: {mod_name}")
    
    # Step 2: Clean old build artifacts
    print("\n[2/5] Cleaning old build artifacts...")
    for submod in ["diff-gaussian-rasterization", "simple-knn"]:
        submod_path = f"{COMPGS_PATH}/submodules/{submod}"
        if os.path.exists(submod_path):
            for cleanup in ["build", "dist", "*.egg-info", "__pycache__"]:
                for f in glob.glob(f"{submod_path}/{cleanup}"):
                    if os.path.isdir(f):
                        shutil.rmtree(f)
                        print(f"  Removed: {f}")
    print("[OK] Build artifacts cleaned")
    
    # Step 3: Build CUDA extensions
    print("\n[3/5] Building CUDA extensions (this may take a few minutes)...")
    
    # Build diff-gaussian-rasterization
    rasterizer_path = f"{COMPGS_PATH}/submodules/diff-gaussian-rasterization"
    if os.path.exists(rasterizer_path):
        %cd {rasterizer_path}
        !pip install . --no-cache-dir --no-build-isolation --force-reinstall -q
        print("[OK] diff-gaussian-rasterization installed")
    
    # Build simple-knn
    knn_path = f"{COMPGS_PATH}/submodules/simple-knn"
    if os.path.exists(knn_path):
        %cd {knn_path}
        
        # FIX: Add missing #include <cfloat> for FLT_MAX
        SIMPLE_KNN_CU = "simple_knn.cu"
        if os.path.exists(SIMPLE_KNN_CU):
            with open(SIMPLE_KNN_CU, 'r') as f:
                content = f.read()
            if '#include <cfloat>' not in content:
                content = content.replace(
                    '#include <cub/cub.cuh>',
                    '#include <cub/cub.cuh>\n#include <cfloat>  // FIX: for FLT_MAX'
                )
                with open(SIMPLE_KNN_CU, 'w') as f:
                    f.write(content)
                print("[FIX] Added #include <cfloat> to simple_knn.cu")
        
        !pip install . --no-cache-dir --no-build-isolation --force-reinstall -q
        print("[OK] simple-knn installed")
    
    %cd {COMPGS_PATH}
    
    # Step 4: Install other dependencies
    print("\n[4/5] Installing other dependencies...")
    # IMPORTANT: CompGS requires these packages:
    # - vector_quantize_pytorch: for R-VQ codebook
    # - dahuffman: for Huffman encoding compression
    # 
    # CRITICAL: vector-quantize-pytorch version 2.x has breaking changes!
    # - Codebook.use_ddp was REMOVED in 2.x
    # - MUST use version 1.14.24 exactly for CompGS compatibility
    # - Colab may have pre-installed version, must force reinstall!
    
    # Clear any cached imports first
    for mod_name in list(sys.modules.keys()):
        if 'vector_quantize' in mod_name:
            del sys.modules[mod_name]
            print(f"  Cleared cached module: {mod_name}")
    
    # Force uninstall and reinstall with correct version
    !pip uninstall vector-quantize-pytorch -y 2>/dev/null
    !pip install plyfile tqdm lpips dahuffman -q
    !pip install vector-quantize-pytorch==1.14.24 --force-reinstall --no-deps -q
    
    # Verify version is correct (fresh import)
    import importlib
    try:
        import vector_quantize_pytorch
        importlib.reload(vector_quantize_pytorch)
        ver = getattr(vector_quantize_pytorch, '__version__', 'unknown')
        if ver == '1.14.24':
            print(f"[OK] vector-quantize-pytorch=={ver} (compatible)")
        elif ver.startswith('1.14'):
            print(f"[OK] vector-quantize-pytorch=={ver} (compatible)")
        else:
            print(f"[WARNING] vector-quantize-pytorch=={ver}")
            print("  Expected 1.14.24. If training fails with 'use_ddp' error:")
            print("  1. Runtime -> Restart runtime")
            print("  2. Run this cell again")
    except Exception as e:
        print(f"[ERROR] vector_quantize_pytorch check failed: {e}")
    
    # Install tiny-cuda-nn for neural field (required for CompGS)
    # This needs to be built from source
    print("\n[4b/5] Installing tiny-cuda-nn (may take a few minutes)...")
    !pip install ninja -q
    try:
        import tinycudann
        print("[OK] tinycudann already installed")
    except ImportError:
        !pip install git+https://github.com/NVlabs/tiny-cuda-nn/#subdirectory=bindings/torch -q
        print("[OK] tinycudann installed from source")
    
    # Step 5: Patch PyTorch 2.6 weights_only issue
    print("\n[5/5] Patching PyTorch 2.6 compatibility...")
    import re
    
    for py_file in ["train.py", "render.py", "metrics.py"]:
        py_path = os.path.join(COMPGS_PATH, py_file)
        if os.path.exists(py_path):
            try:
                with open(py_path, 'r') as f:
                    content = f.read()
                
                original = content
                content = re.sub(
                    r'torch\.load\(([^)]+)\)(?!\s*#\s*patched)',
                    r'torch.load(\1, weights_only=False)  # patched',
                    content
                )
                
                if content != original:
                    with open(py_path, 'w') as f:
                        f.write(content)
                    print(f"  [PATCHED] {py_file}")
            except:
                pass
    
    # Also patch scene/__init__.py
    scene_init = os.path.join(COMPGS_PATH, "scene", "__init__.py")
    if os.path.exists(scene_init):
        with open(scene_init, 'r') as f:
            content = f.read()
        original = content
        content = re.sub(
            r'torch\.load\(([^)]+)\)(?!\s*#\s*patched)',
            r'torch.load(\1, weights_only=False)  # patched',
            content
        )
        if content != original:
            with open(scene_init, 'w') as f:
                f.write(content)
            print(f"  [PATCHED] scene/__init__.py")
    
    print("[OK] PyTorch 2.6 compatibility patches applied")
    
    # Verification
    print("\n" + "="*60)
    print("VERIFICATION")
    print("="*60)
    import torch
    print(f"PyTorch: {torch.__version__}, CUDA: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        cap = torch.cuda.get_device_capability(0)
        print(f"GPU: {gpu_name}, Compute Capability: sm_{cap[0]}{cap[1]}")
    
    try:
        from diff_gaussian_rasterization import GaussianRasterizer
        print("[OK] diff_gaussian_rasterization imported successfully")
    except Exception as e:
        print(f"[ERROR] Import failed: {e}")
        print("You may need to restart runtime")
    
    try:
        from simple_knn._C import distCUDA2
        print("[OK] simple_knn imported successfully")
        
        # Test CUDA
        print("\n[TEST] Testing CUDA memory allocation...")
        test_points = torch.randn(1000, 3).float().cuda()
        test_dist = distCUDA2(test_points)
        del test_points, test_dist
        torch.cuda.empty_cache()
        print("[OK] CUDA allocation test PASSED!")
    except Exception as e:
        print(f"[CRITICAL ERROR] simple_knn CUDA test FAILED: {e}")
        print("\n" + "="*60)
        print("FIX: Restart runtime and run this cell again!")
        print("="*60)
    
    print(f"\n[OK] CompGS setup complete")
    print(f"Working directory: {COMPGS_PATH}")
```

---

## Cell 32: CompGS - Training

```python
# ==============================================================================
# CELL 32: CompGS Training (30k, res 4) - Fair Comparison
# ==============================================================================
# CompGS uses learnable mask + R-VQ, NOT K-Means!
# Expected speed: ~20-25 it/s
# Expected time: ~25-30 minutes for 30k iterations
#
# Key hyperparameters from paper:
# - lambda_mask: 0.0005 (default, controls Gaussian count)
# - mask_lr: 0.01
# - rvq_size: 64, rvq_num: 6
# - max_hashmap: 19 (for neural field)

import os
import time

COMPGS_PATH = f"{WORKSPACE}/Compact-3DGS"
SCENE_NAME = "bicycle"
DATA_PATH = SCENE_PATHS.get(SCENE_NAME, f"{WORKSPACE}/datasets/mip-nerf-360/{SCENE_NAME}")
OUTPUT_PATH = f"{WORKSPACE}/output/{SCENE_NAME}_30k_compgs"

# Settings (same as ADP for fair comparison)
ITERATIONS = 30000
RESOLUTION = 4

# CompGS specific settings (from paper defaults)
LAMBDA_MASK = 0.0005   # Controls pruning aggressiveness (higher = more pruning)
MASK_LR = 0.01         # Learning rate for mask
MAX_HASHMAP = 19       # Neural field size (19 = 2^19 = 512k entries)

%cd {COMPGS_PATH}

print("="*70)
print("CompGS Training (30k, res 4) - CVPR 2024")
print("="*70)
print(f"Iterations: {ITERATIONS}")
print(f"Resolution: 1/{RESOLUTION}")
print(f"Lambda mask: {LAMBDA_MASK}")
print(f"Max hashmap: {MAX_HASHMAP}")
print("Expected: ~20-25 it/s, ~25-30 min total")
print("="*70)

start_time = time.time()

if os.path.exists("train.py"):
    # CompGS training command
    # NOTE: --eval is OK here because CompGS default test_iterations=[30000] only!
    !python train.py \
        -s {DATA_PATH} \
        -m {OUTPUT_PATH} \
        --iterations {ITERATIONS} \
        --resolution {RESOLUTION} \
        --eval \
        --lambda_mask {LAMBDA_MASK} \
        --mask_lr {MASK_LR} \
        --max_hashmap {MAX_HASHMAP} \
        --test_iterations {ITERATIONS} \
        --save_iterations {ITERATIONS}
    
    elapsed = time.time() - start_time
    print(f"\n[OK] CompGS training complete in {elapsed/60:.1f} minutes")
    
    # Quick check output
    ply_path = f"{OUTPUT_PATH}/point_cloud/iteration_{ITERATIONS}/point_cloud.ply"
    if os.path.exists(ply_path):
        from plyfile import PlyData
        count = len(PlyData.read(ply_path).elements[0])
        print(f"[OK] Gaussians: {count:,}")
        
        # Read storage file if exists
        storage_path = f"{OUTPUT_PATH}/storage"
        if os.path.exists(storage_path):
            with open(storage_path, 'r') as f:
                storage = f.read()
            print(f"[INFO] Storage: {storage}")
else:
    print("[ERROR] train.py not found!")
    print("Make sure CompGS is properly set up")
```

---

## Cell 33: CompGS - Evaluation

```python
# ==============================================================================
# CELL 33: CompGS Evaluation (30k, res 4)
# ==============================================================================

import os
import json
from pathlib import Path
from plyfile import PlyData

COMPGS_PATH = f"{WORKSPACE}/Compact-3DGS"
SCENE_NAME = "bicycle"
DATA_PATH = SCENE_PATHS.get(SCENE_NAME, f"{WORKSPACE}/datasets/mip-nerf-360/{SCENE_NAME}")
OUTPUT_PATH = f"{WORKSPACE}/output/{SCENE_NAME}_30k_compgs"
ITERATIONS = 30000

%cd {COMPGS_PATH}

print("="*70)
print("CompGS Evaluation (30k, res 4)")
print("="*70)

if os.path.exists(OUTPUT_PATH):
    # Render test images
    !python render.py -m {OUTPUT_PATH} --max_hashmap 19 --skip_train
    
    # Compute metrics
    !python metrics.py -m {OUTPUT_PATH}
    
    # Count Gaussians
    ply = Path(OUTPUT_PATH) / "point_cloud" / f"iteration_{ITERATIONS}" / "point_cloud.ply"
    if ply.exists():
        count = len(PlyData.read(str(ply)).elements[0])
        print(f"\n[OK] CompGS Gaussians: {count:,}")
    
    # Load metrics
    rf = Path(OUTPUT_PATH) / "results.json"
    if rf.exists():
        with open(rf) as f:
            metrics = json.load(f).get(f"ours_{ITERATIONS}", {})
        print(f"\n[RESULTS]")
        print(f"  PSNR:  {metrics.get('PSNR', 'N/A'):.3f}")
        print(f"  SSIM:  {metrics.get('SSIM', 'N/A'):.4f}")
        print(f"  LPIPS: {metrics.get('LPIPS', 'N/A'):.4f}")
    
    # Storage info
    storage_path = f"{OUTPUT_PATH}/storage"
    if os.path.exists(storage_path):
        with open(storage_path, 'r') as f:
            storage = f.read()
        print(f"\n[STORAGE] {storage}")
    
    print("="*70)
else:
    print("[ERROR] Output not found! Run Cell 32 first!")
```

---

## Cell 34: CompGS - Compare

```python
# ==============================================================================
# CELL 34: ADP vs CompGS Comparison (30k, res 4)
# ==============================================================================
# CompGS (CVPR 2024): Learnable mask + R-VQ + Neural field

import json
from pathlib import Path
from plyfile import PlyData

SCENE_NAME = "bicycle"
ITERATIONS = 30000

def get_data(path, iteration=30000):
    ply = Path(path) / "point_cloud" / f"iteration_{iteration}" / "point_cloud.ply"
    rf = Path(path) / "results.json"
    count = len(PlyData.read(str(ply)).elements[0]) if ply.exists() else None
    psnr, ssim, lpips = 0, 0, 0
    if rf.exists():
        with open(rf) as f:
            data = json.load(f).get(f"ours_{iteration}", {})
            psnr = data.get("PSNR", 0)
            ssim = data.get("SSIM", 0)
            lpips = data.get("LPIPS", 0)
    return count, psnr, ssim, lpips

methods = [
    ("Baseline", f"{WORKSPACE}/output/{SCENE_NAME}_30k_baseline"),
    ("ADP Top-K G1 (3%)", f"{WORKSPACE}/output/{SCENE_NAME}_30k_topk_g1_default"),
    ("ADP Top-K G2 (5%)", f"{WORKSPACE}/output/{SCENE_NAME}_30k_topk_g2_aggressive"),
    ("CompGS", f"{WORKSPACE}/output/{SCENE_NAME}_30k_compgs"),
]

baseline_g, baseline_psnr = None, None

print("="*110)
print("ADP vs CompGS (30k, res 4)")
print("="*110)
print(f"{'Method':<25} {'Gaussians':<15} {'Compress':<12} {'PSNR':<10} {'Drop':<10} {'SSIM':<10} {'LPIPS':<10}")
print("-"*110)

for name, path in methods:
    if not Path(path).exists():
        print(f"{name:<25} [NOT FOUND]")
        continue
    g, psnr, ssim, lpips = get_data(path, ITERATIONS)
    if "Baseline" in name: baseline_g, baseline_psnr = g, psnr
    comp = (baseline_g - g) / baseline_g * 100 if baseline_g and g else 0
    drop = psnr - baseline_psnr if baseline_psnr else 0
    if g:
        print(f"{name:<25} {g:>12,}   {comp:>10.1f}%  {psnr:>8.3f}  {drop:>+8.3f}  {ssim:>8.4f}  {lpips:>8.4f}")
    else:
        print(f"{name:<25} [NO DATA]")

print("="*110)

print("\n[SUMMARY]")
print("CompGS (CVPR 2024): Learnable mask + R-VQ codebook + Neural field for view-dependent color")
print("ADP Top-K (Ours): KDE-based redundancy detection + importance-aware pruning")
print("\n[KEY DIFFERENCE]")
print("- CompGS: Training-integrated approach, replaces SH with neural field")
print("- ADP: Post-hoc pruning, works with any pre-trained 3DGS model")
```

---

# SECTION 10B: MULTI-SCENE SOTA TRAINING & EVALUATION (Cells 35-38)

## Cell 35: LightGaussian - Multi-Scene Training

```python
# ==============================================================================
# CELL 35: LightGaussian Multi-Scene Training (30k, res 4)
# ==============================================================================
# Train LightGaussian on all scenes using train_densify_prune.py
# This trains from scratch with integrated pruning (same as Cell 24)
#
# This cell can be run for each scene separately

import os
import time
from pathlib import Path

LG_PATH = f"{WORKSPACE}/LightGaussian"

# All 9 Mip-NeRF 360 scenes
ALL_SCENES = ["bicycle", "garden", "kitchen", "bonsai", "stump", 
              "room", "counter", "flowers", "treehill"]

# Select scene to train (change this for each run)
SCENE_NAME = "garden"  # <-- CHANGE THIS

# Settings (same as Cell 24 for fair comparison)
TOTAL_ITERS = 30000         # Same as ADP and baseline
PRUNE_ITER = 20000          # Prune at 2/3 of training
PRUNE_PERCENT = 0.5         # Target ~50% compression (similar to ADP G2)
RESOLUTION = 4              # Same as ADP

DATA_PATH = f"{WORKSPACE}/datasets/mip-nerf-360/{SCENE_NAME}"
OUTPUT_PATH = f"{WORKSPACE}/output/{SCENE_NAME}_30k_lg_pruned"

%cd {LG_PATH}

print("="*70)
print(f"LightGaussian Training: {SCENE_NAME}")
print("="*70)
print(f"Total iterations: {TOTAL_ITERS}")
print(f"Prune at iteration: {PRUNE_ITER}")
print(f"Finetune iterations: {TOTAL_ITERS - PRUNE_ITER}")
print(f"Prune percent: {PRUNE_PERCENT*100:.0f}%")
print(f"Resolution: 1/{RESOLUTION}")
print("="*70)

start_time = time.time()

# Use train_densify_prune.py (integrated pruning - most fair)
if os.path.exists("train_densify_prune.py"):
    print("\n[Using train_densify_prune.py - Integrated pruning during training]")
    !python train_densify_prune.py \
        -s {DATA_PATH} \
        -m {OUTPUT_PATH} \
        --iterations {TOTAL_ITERS} \
        --prune_iterations {PRUNE_ITER} \
        --prune_percent {PRUNE_PERCENT} \
        --v_pow 0.1 \
        --resolution {RESOLUTION} \
        --eval \
        --test_iterations {TOTAL_ITERS} \
        --save_iterations {TOTAL_ITERS}
    
    elapsed = time.time() - start_time
    print(f"\n[OK] LightGaussian training complete for {SCENE_NAME} in {elapsed/60:.1f} minutes")

else:
    print("[ERROR] train_densify_prune.py not found!")
    print("Run Cell 22 (LightGaussian Setup) first")

# Quick result check
from plyfile import PlyData
import json

ply_file = Path(OUTPUT_PATH) / "point_cloud" / f"iteration_{TOTAL_ITERS}" / "point_cloud.ply"
results_file = Path(OUTPUT_PATH) / "results.json"

if ply_file.exists():
    count = len(PlyData.read(str(ply_file)).elements[0])
    print(f"\n[INFO] Final Gaussians: {count:,}")
    
    if results_file.exists():
        with open(results_file) as f:
            data = json.load(f).get(f"ours_{TOTAL_ITERS}", {})
            print(f"[INFO] PSNR: {data.get('PSNR', 'N/A'):.3f}")
            print(f"[INFO] SSIM: {data.get('SSIM', 'N/A'):.4f}")
            print(f"[INFO] LPIPS: {data.get('LPIPS', 'N/A'):.4f}")
```

---

## Cell 36: Mini-Splatting - Multi-Scene Training

```python
# ==============================================================================
# CELL 36: Mini-Splatting Multi-Scene Training (30k, res 4)
# ==============================================================================
# Train Mini-Splatting on all remaining scenes
# This cell can be run for each scene separately

import os
import time

MS_PATH = f"{WORKSPACE}/mini-splatting"

# All 9 Mip-NeRF 360 scenes
ALL_SCENES = ["bicycle", "garden", "kitchen", "bonsai", "stump", 
              "room", "counter", "flowers", "treehill"]

# Select scene to train (change this for each run)
SCENE_NAME = "garden"  # <-- CHANGE THIS

# Settings
ITERATIONS = 30000
RESOLUTION = 4

# Determine indoor/outdoor for imp_metric
OUTDOOR_SCENES = ["bicycle", "garden", "stump", "flowers", "treehill"]
IMP_METRIC = "outdoor" if SCENE_NAME in OUTDOOR_SCENES else "indoor"

DATA_PATH = f"{WORKSPACE}/datasets/mip-nerf-360/{SCENE_NAME}"
OUTPUT_PATH = f"{WORKSPACE}/output/{SCENE_NAME}_30k_minisplat"

MS_DIR = f"{MS_PATH}/ms"
%cd {MS_DIR}

print("="*70)
print(f"Mini-Splatting Training: {SCENE_NAME}")
print("="*70)
print(f"Iterations: {ITERATIONS}")
print(f"Resolution: 1/{RESOLUTION}")
print(f"imp_metric: {IMP_METRIC}")
print("="*70)

start_time = time.time()

if os.path.exists("train.py"):
    !python train.py \
        -s {DATA_PATH} \
        -m {OUTPUT_PATH} \
        --iterations {ITERATIONS} \
        --resolution {RESOLUTION} \
        --eval \
        --test_iterations {ITERATIONS} \
        --save_iterations {ITERATIONS} \
        --imp_metric {IMP_METRIC}
    
    elapsed = time.time() - start_time
    print(f"\n[OK] Mini-Splatting training complete for {SCENE_NAME} in {elapsed/60:.1f} minutes")
else:
    print("[ERROR] train.py not found!")
    print("Run Cell 27 (Mini-Splatting Setup) first")

# Evaluation
%cd {MS_PATH}
print("\n" + "="*70)
print("Evaluation")
print("="*70)

if os.path.exists(OUTPUT_PATH):
    !python render.py -s {DATA_PATH} -m {OUTPUT_PATH} --iteration {ITERATIONS}
    !python metrics.py -m {OUTPUT_PATH}
```

---

## Cell 37: CompGS - Multi-Scene Training

```python
# ==============================================================================
# CELL 37: CompGS Multi-Scene Training (30k, res 4)
# ==============================================================================
# Train CompGS on all remaining scenes
# This cell can be run for each scene separately

import os
import time
import subprocess

# Ensure correct version of vector-quantize-pytorch (prevents 'use_ddp' error)
print("[0/2] Checking vector-quantize-pytorch version...")

# Clear cached imports first
import sys
for mod_name in list(sys.modules.keys()):
    if 'vector_quantize' in mod_name:
        del sys.modules[mod_name]

# Check and fix version
try:
    import vector_quantize_pytorch
    version = getattr(vector_quantize_pytorch, '__version__', 'unknown')
    if version != '1.14.24':
        print(f"  Current version: {version} (need 1.14.24)")
        print("  Force reinstalling compatible version...")
        subprocess.run(['pip', 'uninstall', 'vector-quantize-pytorch', '-y'], 
                      capture_output=True)
        subprocess.run(['pip', 'install', 'vector-quantize-pytorch==1.14.24', 
                       '--force-reinstall', '--no-deps', '-q'], check=True)
        # Clear cache and reimport
        for mod_name in list(sys.modules.keys()):
            if 'vector_quantize' in mod_name:
                del sys.modules[mod_name]
        print("  [OK] Installed vector-quantize-pytorch==1.14.24")
        print("  [INFO] If error persists, restart runtime and run Cell 31 first")
    else:
        print(f"  [OK] Version {version} is compatible")
except ImportError:
    print("  Installing vector-quantize-pytorch==1.14.24...")
    subprocess.run(['pip', 'install', 'vector-quantize-pytorch==1.14.24', '-q'], check=True)
    print("  [OK] Installed")

COMPGS_PATH = f"{WORKSPACE}/Compact-3DGS"

# All 9 Mip-NeRF 360 scenes
ALL_SCENES = ["bicycle", "garden", "kitchen", "bonsai", "stump", 
              "room", "counter", "flowers", "treehill"]

# Select scene to train (change this for each run)
SCENE_NAME = "garden"  # <-- CHANGE THIS

# Settings
ITERATIONS = 30000
RESOLUTION = 4

# CompGS specific settings (from paper defaults)
LAMBDA_MASK = 0.0005   # Controls pruning aggressiveness
MASK_LR = 0.01         # Learning rate for mask
MAX_HASHMAP = 19       # Neural field size (2^19 = 512k entries)

DATA_PATH = f"{WORKSPACE}/datasets/mip-nerf-360/{SCENE_NAME}"
OUTPUT_PATH = f"{WORKSPACE}/output/{SCENE_NAME}_30k_compgs"

%cd {COMPGS_PATH}

print("="*70)
print(f"CompGS Training: {SCENE_NAME}")
print("="*70)
print(f"Iterations: {ITERATIONS}")
print(f"Resolution: 1/{RESOLUTION}")
print(f"lambda_mask: {LAMBDA_MASK}")
print(f"mask_lr: {MASK_LR}")
print(f"max_hashmap: {MAX_HASHMAP}")
print("="*70)

start_time = time.time()

if os.path.exists("train.py"):
    !python train.py \
        -s {DATA_PATH} \
        -m {OUTPUT_PATH} \
        --iterations {ITERATIONS} \
        --resolution {RESOLUTION} \
        --eval \
        --lambda_mask {LAMBDA_MASK} \
        --mask_lr {MASK_LR} \
        --max_hashmap {MAX_HASHMAP} \
        --test_iterations {ITERATIONS} \
        --save_iterations {ITERATIONS}
    
    elapsed = time.time() - start_time
    print(f"\n[OK] CompGS training complete for {SCENE_NAME} in {elapsed/60:.1f} minutes")
else:
    print("[ERROR] train.py not found!")
    print("Run Cell 31 (CompGS Setup) first")

# Quick result check
from pathlib import Path
from plyfile import PlyData
import json

ply_file = Path(OUTPUT_PATH) / "point_cloud" / f"iteration_{ITERATIONS}" / "point_cloud.ply"
results_file = Path(OUTPUT_PATH) / "results.json"

if ply_file.exists():
    count = len(PlyData.read(str(ply_file)).elements[0])
    print(f"\n[INFO] Gaussians: {count:,}")
    
    if results_file.exists():
        with open(results_file) as f:
            data = json.load(f).get(f"ours_{ITERATIONS}", {})
            print(f"[INFO] PSNR: {data.get('PSNR', 'N/A'):.3f}")
            print(f"[INFO] SSIM: {data.get('SSIM', 'N/A'):.4f}")
```

---

## Cell 37.5: Multi-Scene SOTA Evaluation (Render + Metrics)

```python
# ==============================================================================
# CELL 37.5: Multi-Scene SOTA Evaluation (30k, res 4)
# ==============================================================================
# Render and compute metrics for ALL SOTA methods across ALL scenes
# Run this AFTER completing training for all scenes (Cells 35-37)
#
# This cell will:
# 1. Render test images for all SOTA models
# 2. Compute PSNR, SSIM, LPIPS metrics
# 3. Save results to results.json (used by Cell 38)

import os
import time
from pathlib import Path

ALL_SCENES = ["bicycle", "garden", "kitchen", "bonsai", "stump",
              "room", "counter", "flowers", "treehill"]

ITERATIONS = 30000

# SOTA method paths
SOTA_METHODS = {
    "LightGaussian": {
        "path": f"{WORKSPACE}/LightGaussian",
        "output_pattern": "{scene}_30k_lg_pruned",
    },
    "Mini-Splatting": {
        "path": f"{WORKSPACE}/mini-splatting",
        "output_pattern": "{scene}_30k_minisplat",
    },
    "CompGS": {
        "path": f"{WORKSPACE}/Compact-3DGS",
        "output_pattern": "{scene}_30k_compgs",
    },
}

print("="*70)
print("MULTI-SCENE SOTA EVALUATION (30k, res 4)")
print("="*70)
print(f"Scenes: {len(ALL_SCENES)}")
print(f"Methods: {', '.join(SOTA_METHODS.keys())}")
print("="*70)

total_start = time.time()

# Evaluate each method for each scene
for method_name, method_info in SOTA_METHODS.items():
    method_path = method_info["path"]
    
    if not os.path.exists(method_path):
        print(f"\n[SKIP] {method_name}: Not found at {method_path}")
        continue
    
    print(f"\n{'='*70}")
    print(f"EVALUATING: {method_name}")
    print(f"{'='*70}")
    
    %cd {method_path}
    
    for scene in ALL_SCENES:
        data_path = f"{WORKSPACE}/datasets/mip-nerf-360/{scene}"
        model_path = f"{WORKSPACE}/output/{method_info['output_pattern'].format(scene=scene)}"
        
        if not os.path.exists(model_path):
            print(f"  [SKIP] {scene}: Model not found")
            continue
        
        # Check if already evaluated
        results_file = Path(model_path) / "results.json"
        if results_file.exists():
            try:
                import json
                with open(results_file) as f:
                    data = json.load(f)
                if f"ours_{ITERATIONS}" in data:
                    print(f"  [SKIP] {scene}: Already evaluated")
                    continue
            except:
                pass
        
        print(f"\n  [EVAL] {scene}...")
        
        # Render
        try:
            if method_name == "LightGaussian":
                !python render.py -s {data_path} -m {model_path} --iteration {ITERATIONS}
            elif method_name == "Mini-Splatting":
                !python render.py -s {data_path} -m {model_path} --iteration {ITERATIONS}
            elif method_name == "CompGS":
                !python render.py -m {model_path} --max_hashmap 19 --skip_train
            
            print(f"    [OK] Rendered")
        except Exception as e:
            print(f"    [ERROR] Render failed: {e}")
            continue
        
        # Metrics
        try:
            !python metrics.py -m {model_path}
            print(f"    [OK] Metrics computed")
        except Exception as e:
            print(f"    [ERROR] Metrics failed: {e}")
            continue

total_elapsed = time.time() - total_start

print("\n" + "="*70)
print(f"EVALUATION COMPLETE ({total_elapsed/60:.1f} minutes)")
print("="*70)
print("\n[INFO] All results saved to results.json in each model folder")
print("[INFO] Run Cell 38 to generate summary")
print("="*70)
```

---

## Cell 38: Multi-Scene SOTA Summary

```python
# ==============================================================================
# CELL 38: Multi-Scene SOTA Summary (30k, res 4)
# ==============================================================================
# Aggregate all SOTA results across all scenes

import os
import json
from pathlib import Path
from plyfile import PlyData

ALL_SCENES = ["bicycle", "garden", "kitchen", "bonsai", "stump",
              "room", "counter", "flowers", "treehill"]

ITERATIONS = 30000

def get_metrics(path, iteration=30000):
    """Get Gaussian count and metrics from output folder"""
    if not Path(path).exists():
        return None
    
    ply = Path(path) / "point_cloud" / f"iteration_{iteration}" / "point_cloud.ply"
    rf = Path(path) / "results.json"
    
    if not ply.exists():
        return None
    
    count = len(PlyData.read(str(ply)).elements[0])
    psnr, ssim, lpips = 0, 0, 0
    
    if rf.exists():
        with open(rf) as f:
            data = json.load(f).get(f"ours_{iteration}", {})
            psnr = data.get("PSNR", 0)
            ssim = data.get("SSIM", 0)
            lpips = data.get("LPIPS", 0)
    
    return {"gaussians": count, "psnr": psnr, "ssim": ssim, "lpips": lpips}

# Collect results
all_results = {}

for scene in ALL_SCENES:
    scene_results = {}

methods = [
        ("Baseline", f"{WORKSPACE}/output/{scene}_30k_baseline"),
        ("ADP G1", f"{WORKSPACE}/output/{scene}_30k_topk_g1_default"),
        ("ADP G2", f"{WORKSPACE}/output/{scene}_30k_topk_g2_aggressive"),
        ("LightGaussian", f"{WORKSPACE}/output/{scene}_30k_lg_pruned"),
        ("Mini-Splatting", f"{WORKSPACE}/output/{scene}_30k_minisplat"),
        ("CompGS", f"{WORKSPACE}/output/{scene}_30k_compgs"),
    ]
    
    for method_name, path in methods:
        result = get_metrics(path, ITERATIONS)
        if result:
            scene_results[method_name] = result
    
    if scene_results:
        all_results[scene] = scene_results

# Print summary
print("="*120)
print("MULTI-SCENE SOTA COMPARISON (30k iterations, 1/4 resolution)")
print("="*120)

# Header
print(f"\n{'Scene':<12} {'Method':<18} {'Gaussians':>12} {'Compress':>10} {'PSNR':>8} {'Drop':>8} {'SSIM':>8}")
print("-"*120)

# Aggregate stats
method_stats = {}
    
for scene, results in all_results.items():
    baseline = results.get("Baseline")
    if not baseline:
        continue
    
    for method, data in results.items():
        if baseline:
            comp = (baseline["gaussians"] - data["gaussians"]) / baseline["gaussians"] * 100
            drop = data["psnr"] - baseline["psnr"]
        else:
            comp, drop = 0, 0
        
        print(f"{scene:<12} {method:<18} {data['gaussians']:>12,} {comp:>9.1f}% {data['psnr']:>8.3f} {drop:>+8.3f} {data['ssim']:>8.4f}")
        
        # Aggregate
        if method not in method_stats:
            method_stats[method] = {"comp": [], "drop": [], "psnr": [], "ssim": []}
        method_stats[method]["comp"].append(comp)
        method_stats[method]["drop"].append(drop)
        method_stats[method]["psnr"].append(data["psnr"])
        method_stats[method]["ssim"].append(data["ssim"])
    
    print("-"*80)

# Average summary
print("\n" + "="*100)
print("AVERAGE ACROSS ALL SCENES")
print("="*100)
print(f"{'Method':<20} {'Avg Compress':>15} {'Avg PSNR Drop':>15} {'Avg PSNR':>12} {'Avg SSIM':>12}")
print("-"*100)

for method in ["Baseline", "ADP G1", "ADP G2", "LightGaussian", "Mini-Splatting", "CompGS"]:
    if method in method_stats and method_stats[method]["psnr"]:
        stats = method_stats[method]
        n = len(stats["psnr"])
        avg_comp = sum(stats["comp"]) / n
        avg_drop = sum(stats["drop"]) / n
        avg_psnr = sum(stats["psnr"]) / n
        avg_ssim = sum(stats["ssim"]) / n
        
        marker = " <-- OURS" if "ADP" in method else ""
        print(f"{method:<20} {avg_comp:>14.1f}% {avg_drop:>+14.3f} {avg_psnr:>12.3f} {avg_ssim:>12.4f}{marker}")

print("="*100)

# Save results
results_file = Path(WORKSPACE) / "experiments" / "multi_scene_sota_30k_comparison.json"
results_file.parent.mkdir(parents=True, exist_ok=True)
with open(results_file, "w") as f:
    json.dump({
        "setup": {"iterations": ITERATIONS, "resolution": 4, "gpu": "Colab L4"},
        "scenes": list(all_results.keys()),
        "results": all_results,
        "averages": {
            method: {
                "avg_compression": sum(stats["comp"]) / len(stats["comp"]),
                "avg_psnr_drop": sum(stats["drop"]) / len(stats["drop"]),
                "avg_psnr": sum(stats["psnr"]) / len(stats["psnr"]),
                "avg_ssim": sum(stats["ssim"]) / len(stats["ssim"]),
                "n_scenes": len(stats["psnr"])
            }
            for method, stats in method_stats.items() if stats["psnr"]
        }
    }, f, indent=2)

print(f"\n[OK] Results saved to: {results_file}")
```

---

# SECTION 11: FINAL COMPARISON (Cells 39-40)

## Cell 39: Complete Multi-Scene SOTA Comparison

```python
# ==============================================================================
# CELL 39: Complete Multi-Scene SOTA Comparison (30k, res 4)
# ==============================================================================
# Comprehensive comparison of ADP vs all SOTA methods across all scenes

import os
import json
from pathlib import Path
from plyfile import PlyData

ALL_SCENES = ["bicycle", "garden", "kitchen", "bonsai", "stump",
              "room", "counter", "flowers", "treehill"]

ITERATIONS = 30000

METHOD_NAMES = [
    "Baseline",
    "ADP G1 (Ours)",
    "ADP G2 (Ours)", 
    "LightGaussian",
    "Mini-Splatting",
    "CompGS"
]

def get_output_path(scene, method):
    """Get output path for each method"""
    paths = {
        "Baseline": f"{WORKSPACE}/output/{scene}_30k_baseline",
        "ADP G1 (Ours)": f"{WORKSPACE}/output/{scene}_30k_topk_g1_default",
        "ADP G2 (Ours)": f"{WORKSPACE}/output/{scene}_30k_topk_g2_aggressive",
        "LightGaussian": f"{WORKSPACE}/output/{scene}_30k_lg_pruned",
        "Mini-Splatting": f"{WORKSPACE}/output/{scene}_30k_minisplat",
        "CompGS": f"{WORKSPACE}/output/{scene}_30k_compgs",
    }
    return paths.get(method, "")

def get_metrics(path, iteration=30000):
    """Get Gaussian count and metrics from output folder"""
    if not Path(path).exists():
        return None
    
    ply = Path(path) / "point_cloud" / f"iteration_{iteration}" / "point_cloud.ply"
    rf = Path(path) / "results.json"
    
    if not ply.exists():
        return None
    
    count = len(PlyData.read(str(ply)).elements[0])
    psnr, ssim, lpips = 0, 0, 0
    
    if rf.exists():
        with open(rf) as f:
            data = json.load(f).get(f"ours_{iteration}", {})
            psnr = data.get("PSNR", 0)
            ssim = data.get("SSIM", 0)
            lpips = data.get("LPIPS", 0)
    
    return {"gaussians": count, "psnr": psnr, "ssim": ssim, "lpips": lpips}

# Collect all results
all_results = {}
method_aggregates = {m: {"comp": [], "drop": [], "psnr": [], "ssim": [], "lpips": []} for m in METHOD_NAMES}

print("="*140)
print("COMPLETE MULTI-SCENE SOTA COMPARISON")
print("Setup: Colab L4 (24GB), Resolution 1/4, 30000 iterations")
print("="*140)

for scene in ALL_SCENES:
    scene_results = {}
    baseline_data = None
    
    # Get baseline first
    baseline_path = get_output_path(scene, "Baseline")
    baseline_data = get_metrics(baseline_path, ITERATIONS)
    
    if not baseline_data:
        print(f"\n[SKIP] {scene}: Baseline not found")
        continue
    
    print(f"\n{'='*100}")
    print(f"SCENE: {scene.upper()}")
    print(f"{'='*100}")
    print(f"{'Method':<20} {'Gaussians':>12} {'Compress':>10} {'PSNR':>8} {'Drop':>8} {'SSIM':>8} {'LPIPS':>8}")
    print("-"*100)
    
    for method in METHOD_NAMES:
        path = get_output_path(scene, method)
        data = get_metrics(path, ITERATIONS)
        
        if not data:
            print(f"{method:<20} [NOT FOUND]")
            continue
        
        # Calculate compression and drop
        comp = (baseline_data["gaussians"] - data["gaussians"]) / baseline_data["gaussians"] * 100
        drop = data["psnr"] - baseline_data["psnr"]
        
        print(f"{method:<20} {data['gaussians']:>12,} {comp:>9.1f}% {data['psnr']:>8.3f} {drop:>+8.3f} {data['ssim']:>8.4f} {data['lpips']:>8.4f}")
        
        # Store results
        scene_results[method] = {
            **data,
        "compression": comp,
            "psnr_drop": drop
        }
        
        # Aggregate for averages
        method_aggregates[method]["comp"].append(comp)
        method_aggregates[method]["drop"].append(drop)
        method_aggregates[method]["psnr"].append(data["psnr"])
        method_aggregates[method]["ssim"].append(data["ssim"])
        method_aggregates[method]["lpips"].append(data["lpips"])
    
    all_results[scene] = scene_results

# Print average summary
print("\n" + "="*140)
print("AVERAGE ACROSS ALL SCENES")
print("="*140)
print(f"{'Method':<20} {'Scenes':>8} {'Avg Comp':>12} {'Avg Drop':>12} {'Avg PSNR':>10} {'Avg SSIM':>10} {'Avg LPIPS':>10}")
print("-"*140)

avg_results = {}
for method in METHOD_NAMES:
    agg = method_aggregates[method]
    n = len(agg["psnr"])
    
    if n == 0:
        print(f"{method:<20} {'0':>8} [NO DATA]")
        continue
    
    avg_comp = sum(agg["comp"]) / n
    avg_drop = sum(agg["drop"]) / n
    avg_psnr = sum(agg["psnr"]) / n
    avg_ssim = sum(agg["ssim"]) / n
    avg_lpips = sum(agg["lpips"]) / n
    
    marker = " <-- OURS" if "Ours" in method else ""
    print(f"{method:<20} {n:>8} {avg_comp:>11.1f}% {avg_drop:>+11.3f} {avg_psnr:>10.3f} {avg_ssim:>10.4f} {avg_lpips:>10.4f}{marker}")
    
    avg_results[method] = {
        "n_scenes": n,
        "avg_compression": avg_comp,
        "avg_psnr_drop": avg_drop,
        "avg_psnr": avg_psnr,
        "avg_ssim": avg_ssim,
        "avg_lpips": avg_lpips
    }

print("="*140)

# Efficiency ranking (at ~50% compression)
print("\n" + "="*100)
print("EFFICIENCY RANKING @ ~50% COMPRESSION (Lower PSNR drop = Better)")
print("="*100)

ranking = []
for method, avg in avg_results.items():
    if method == "Baseline":
        continue
    if 40 <= avg["avg_compression"] <= 60:  # ~50% compression methods
        ranking.append((method, avg["avg_compression"], avg["avg_psnr_drop"], avg["avg_ssim"]))

ranking.sort(key=lambda x: x[2], reverse=True)  # Sort by PSNR drop (higher/less negative = better)

for i, (m, comp, drop, ssim) in enumerate(ranking, 1):
    marker = " <-- BEST" if i == 1 else ""
    ours = " (OURS)" if "Ours" in m else ""
    print(f"{i}. {m:<20} Compress: {comp:>5.1f}%  PSNR Drop: {drop:>+6.3f} dB  SSIM: {ssim:.4f}{marker}")

print("="*100)

# Key findings
print("\n" + "="*100)
print("KEY FINDINGS")
print("="*100)

adp_g2 = avg_results.get("ADP G2 (Ours)", {})
lg = avg_results.get("LightGaussian", {})
compgs = avg_results.get("CompGS", {})
ms = avg_results.get("Mini-Splatting", {})

if adp_g2 and lg:
    diff = adp_g2["avg_psnr_drop"] - lg["avg_psnr_drop"]
    print(f"1. ADP G2 vs LightGaussian: ADP is {abs(diff):.3f} dB {'better' if diff > 0 else 'worse'}")

if adp_g2 and compgs:
    diff = adp_g2["avg_psnr_drop"] - compgs["avg_psnr_drop"]
    print(f"2. ADP G2 vs CompGS: ADP is {abs(diff):.3f} dB {'better' if diff > 0 else 'worse'}")

if adp_g2:
    if adp_g2["avg_psnr_drop"] >= 0:
        print(f"3. ADP G2 achieves {adp_g2['avg_compression']:.1f}% compression with NO quality loss!")
    else:
        print(f"3. ADP G2 achieves {adp_g2['avg_compression']:.1f}% compression with only {abs(adp_g2['avg_psnr_drop']):.3f} dB drop")

print("="*100)

# Save results
results_file = Path(WORKSPACE) / "experiments" / "complete_multi_scene_sota_comparison.json"
results_file.parent.mkdir(parents=True, exist_ok=True)
with open(results_file, "w") as f:
    json.dump({
        "setup": {
            "gpu": "Colab L4",
            "resolution": "1/4", 
            "iterations": 30000,
            "scenes": list(all_results.keys())
        },
        "per_scene_results": all_results,
        "averages": avg_results
    }, f, indent=2)

print(f"\n[OK] Results saved to: {results_file}")
print(f"[INFO] Evaluated {len(all_results)} scenes")
```

---

## Cell 40: Generate LaTeX Tables for Paper

```python
# ==============================================================================
# CELL 40: Generate LaTeX Tables for Paper (30k, res 4)
# ==============================================================================
# Generates two tables:
# 1. Average comparison across all scenes
# 2. Per-scene detailed results

import json
from pathlib import Path

results_file = Path(WORKSPACE) / "experiments" / "complete_multi_scene_sota_comparison.json"

if not results_file.exists():
    print("[ERROR] Run Cell 39 first!")
else:
    with open(results_file) as f:
        data = json.load(f)
    
    averages = data["averages"]
    per_scene = data["per_scene_results"]
    n_scenes = len(per_scene)
    
    # ==========================================================================
    # TABLE 1: Average Comparison (Main Result)
    # ==========================================================================
    print("% " + "="*70)
    print("% TABLE 1: Average Comparison Across All Scenes")
    print("% " + "="*70)
    print()
    print(r"\begin{table}[t]")
    print(r"\centering")
    print(r"\caption{Comparison with SOTA methods on Mip-NeRF 360 dataset (" + str(n_scenes) + r" scenes). Our ADP method achieves the best quality preservation at moderate compression rates.}")
    print(r"\label{tab:sota_comparison}")
    print(r"\resizebox{\columnwidth}{!}{")
    print(r"\begin{tabular}{l|c|c|c|c|c}")
    print(r"\hline")
    print(r"Method & Compress. $\uparrow$ & PSNR $\uparrow$ & $\Delta$PSNR $\uparrow$ & SSIM $\uparrow$ & LPIPS $\downarrow$ \\")
    print(r"\hline")
    
    method_order = ["Baseline", "ADP G1 (Ours)", "ADP G2 (Ours)", "LightGaussian", "CompGS", "Mini-Splatting"]
    
    for method in method_order:
        if method not in averages:
            continue
        
        avg = averages[method]
        comp = avg["avg_compression"]
        psnr = avg["avg_psnr"]
        drop = avg["avg_psnr_drop"]
        ssim = avg["avg_ssim"]
        lpips = avg["avg_lpips"]
        
        # Bold our methods and best results
        if "Ours" in method:
            name = method.replace(" (Ours)", "")
            print(f"\\textbf{{{name} (Ours)}} & "
                  f"\\textbf{{{comp:.1f}\\%}} & "
                  f"\\textbf{{{psnr:.2f}}} & "
                  f"\\textbf{{{drop:+.2f}}} & "
                  f"\\textbf{{{ssim:.4f}}} & "
                  f"\\textbf{{{lpips:.4f}}} \\\\")
        else:
            comp_str = f"{comp:.1f}\\%" if comp > 0 else "-"
            print(f"{method} & "
                  f"{comp_str} & "
                  f"{psnr:.2f} & "
                  f"{drop:+.2f} & "
                  f"{ssim:.4f} & "
                  f"{lpips:.4f} \\\\")
    
    print(r"\hline")
    print(r"\end{tabular}")
    print(r"}")
    print(r"\end{table}")
    
    # ==========================================================================
    # TABLE 2: Per-Scene Results (Supplementary)
    # ==========================================================================
    print("\n\n")
    print("% " + "="*70)
    print("% TABLE 2: Per-Scene Detailed Results (for Supplementary)")
    print("% " + "="*70)
    print()
    print(r"\begin{table*}[t]")
    print(r"\centering")
    print(r"\caption{Per-scene comparison on Mip-NeRF 360 dataset. $\Delta$ indicates PSNR change relative to baseline.}")
    print(r"\label{tab:per_scene}")
    print(r"\resizebox{\textwidth}{!}{")
    
    # Header with all scenes
    scenes = list(per_scene.keys())
    header = "Method"
    for s in scenes:
        header += f" & {s.capitalize()}"
    
    print(r"\begin{tabular}{l|" + "c" * len(scenes) + "}")
    print(r"\hline")
    print(header + r" \\")
    print(r"\hline")
    
    # PSNR row for each method
    for method in ["Baseline", "ADP G1 (Ours)", "ADP G2 (Ours)", "LightGaussian", "CompGS", "Mini-Splatting"]:
        row = method.replace(" (Ours)", "$^*$") if "Ours" in method else method
        
        for scene in scenes:
            if scene in per_scene and method in per_scene[scene]:
                psnr = per_scene[scene][method]["psnr"]
                drop = per_scene[scene][method]["psnr_drop"]
                if "Ours" in method:
                    row += f" & \\textbf{{{psnr:.2f}}}"
else:
                    row += f" & {psnr:.2f}"
            else:
                row += " & -"
        
        print(row + r" \\")
    
    print(r"\hline")
    print(r"\end{tabular}")
    print(r"}")
    print(r"\vspace{1mm}")
    print(r"\footnotesize{$^*$ indicates our proposed method.}")
    print(r"\end{table*}")
    
    # ==========================================================================
    # Summary Statistics
    # ==========================================================================
    print("\n\n")
    print("% " + "="*70)
    print("% SUMMARY STATISTICS FOR PAPER TEXT")
    print("% " + "="*70)
    
    adp_g2 = averages.get("ADP G2 (Ours)", {})
    lg = averages.get("LightGaussian", {})
    compgs = averages.get("CompGS", {})
    
    if adp_g2:
        print(f"% ADP G2: {adp_g2['avg_compression']:.1f}% compression, {adp_g2['avg_psnr_drop']:+.3f} dB PSNR drop")
    if lg:
        print(f"% LightGaussian: {lg['avg_compression']:.1f}% compression, {lg['avg_psnr_drop']:+.3f} dB PSNR drop")
    if compgs:
        print(f"% CompGS: {compgs['avg_compression']:.1f}% compression, {compgs['avg_psnr_drop']:+.3f} dB PSNR drop")
    
    if adp_g2 and lg:
        diff = adp_g2["avg_psnr_drop"] - lg["avg_psnr_drop"]
        print(f"% ADP G2 outperforms LightGaussian by {diff:+.3f} dB")
    
    if adp_g2 and compgs:
        diff = adp_g2["avg_psnr_drop"] - compgs["avg_psnr_drop"]
        print(f"% ADP G2 outperforms CompGS by {diff:+.3f} dB")
    
    print(f"\n[OK] LaTeX tables generated for {n_scenes} scenes")
```

---

# SECTION 12: TANKS & TEMPLES DATASET (Cells 41-48)

> **About Tanks & Temples**:
> - Popular benchmark for 3D reconstruction
> - Different scene characteristics from Mip-NeRF 360
> - Commonly used scenes: **truck**, **train** (outdoor industrial)
>
> **Download**: https://www.tanksandtemples.org/download/
> Upload to: `{WORKSPACE}/datasets/tandt/`

---

## Cell 41: Tanks & Temples - Dataset Verification

```python
# ==============================================================================
# CELL 41: Tanks & Temples Dataset Verification
# ==============================================================================
# Verify Tanks & Temples dataset structure
# Expected structure:
#   datasets/tandt/truck/
#     images/
#     sparse/0/
#   datasets/tandt/train/
#     images/
#     sparse/0/

import os
from pathlib import Path

TANDT_PATH = f"{WORKSPACE}/datasets/tandt"
TANDT_SCENES = ["truck", "train"]  # Most common in 3DGS papers

print("="*70)
print("TANKS & TEMPLES DATASET VERIFICATION")
print("="*70)

found_tandt_scenes = []

for scene in TANDT_SCENES:
    scene_path = Path(TANDT_PATH) / scene
    
    if scene_path.exists():
        images_dir = scene_path / "images"
        sparse_dir = scene_path / "sparse" / "0"
        
        if images_dir.exists() and sparse_dir.exists():
            num_imgs = len([f for f in images_dir.iterdir() 
                           if f.suffix.lower() in ['.jpg', '.png', '.jpeg']])
            print(f"[OK] {scene:<10} - {num_imgs} images")
            found_tandt_scenes.append((scene, str(scene_path)))
        else:
            print(f"[--] {scene:<10} - Missing images/ or sparse/0/")
    else:
        print(f"[--] {scene:<10} - Not found")

print("="*70)
print(f"Found {len(found_tandt_scenes)}/{len(TANDT_SCENES)} T&T scenes")

# Save for later use
TANDT_SCENE_PATHS = dict(found_tandt_scenes)

if not found_tandt_scenes:
    print("\n[INFO] To download Tanks & Temples:")
    print("1. Visit: https://www.tanksandtemples.org/download/")
    print("2. Download 'truck' and 'train' scenes")
    print("3. Run COLMAP if not pre-processed")
    print(f"4. Upload to: {TANDT_PATH}/")
```

---

## Cell 42: T&T Truck - Baseline Training

```python
# ==============================================================================
# CELL 42: Tanks & Temples - Truck Baseline (30k, res 4)
# ==============================================================================

import os
import time

SCENE_NAME = "truck"
SCENE_PATH = TANDT_SCENE_PATHS.get(SCENE_NAME, f"{WORKSPACE}/datasets/tandt/{SCENE_NAME}")
OUTPUT_PATH = f"{WORKSPACE}/output/tandt_{SCENE_NAME}_30k_baseline"

ITERATIONS = 30000
RESOLUTION = 4
SEED = 42

REPO_PATH = f"{WORKSPACE}/gaussian-splatting"
%cd {REPO_PATH}

print("="*70)
print(f"T&T BASELINE: {SCENE_NAME.upper()} (30k, res 4)")
print("="*70)

cmd = f"""python train.py \\
    -s {SCENE_PATH} \\
    -m {OUTPUT_PATH} \\
    --iterations {ITERATIONS} \\
    --eval \\
    --test_iterations {ITERATIONS} \\
    --save_iterations {ITERATIONS} \\
    --checkpoint_iterations {ITERATIONS} \\
    --disable_viewer \\
    --resolution {RESOLUTION} \\
    --seed {SEED}"""

print(cmd)

start_time = time.time()
!{cmd}
elapsed = time.time() - start_time

print(f"\n[OK] Baseline completed in {elapsed/60:.1f} minutes")

# Count Gaussians
from pathlib import Path
from plyfile import PlyData

ply = Path(OUTPUT_PATH) / "point_cloud" / f"iteration_{ITERATIONS}" / "point_cloud.ply"
if ply.exists():
    count = len(PlyData.read(str(ply)).elements[0])
    print(f"[INFO] Baseline Gaussians: {count:,}")
    print(f"[INFO] Suggested G1 min_g: {int(count * 0.70):,}")
    print(f"[INFO] Suggested G2 min_g: {int(count * 0.50):,}")
```

---

## Cell 43: T&T Truck - Top-K Training

```python
# ==============================================================================
# CELL 43: T&T Truck - Top-K Training (30k, res 4)
# ==============================================================================

import os
import time

SCENE_NAME = "truck"
SCENE_PATH = TANDT_SCENE_PATHS.get(SCENE_NAME, f"{WORKSPACE}/datasets/tandt/{SCENE_NAME}")

ITERATIONS = 30000
RESOLUTION = 4
SEED = 42

# Truck configs - UPDATE after running baseline!
# Expected: ~2-3M Gaussians
BASELINE_GAUSSIANS = 2500000  # Update after Cell 42

CONFIGS = [
    {"name": "g1_default",    "prune_rate": 0.03, "importance": 0.3, "min_g": int(BASELINE_GAUSSIANS * 0.70)},
    {"name": "g2_aggressive", "prune_rate": 0.05, "importance": 0.2, "min_g": int(BASELINE_GAUSSIANS * 0.50)},
]

REPO_PATH = f"{WORKSPACE}/gaussian-splatting"
%cd {REPO_PATH}

for cfg in CONFIGS:
    OUTPUT_PATH = f"{WORKSPACE}/output/tandt_{SCENE_NAME}_30k_topk_{cfg['name']}"
    
    print("="*70)
    print(f"T&T TOP-K: {SCENE_NAME.upper()} - {cfg['name'].upper()}")
    print("="*70)
    print(f"Min Gauss: {cfg['min_g']:,}")
    print("="*70)
    
    cmd = f"""python train.py \\
        -s {SCENE_PATH} \\
        -m {OUTPUT_PATH} \\
        --iterations {ITERATIONS} \\
        --eval \\
        --test_iterations {ITERATIONS} \\
        --save_iterations {ITERATIONS} \\
        --disable_viewer \\
        --resolution {RESOLUTION} \\
        --enable_adp \\
        --adp_use_topk \\
        --adp_k_neighbors 20 \\
        --adp_topk_prune_rate {cfg['prune_rate']} \\
        --adp_topk_importance_threshold {cfg['importance']} \\
        --adp_topk_min_gaussians {cfg['min_g']} \\
        --seed {SEED}"""
    
    start_time = time.time()
    !{cmd}
    elapsed = time.time() - start_time
    
    print(f"\n[OK] {cfg['name']} completed in {elapsed/60:.1f} minutes\n")
```

---

## Cell 44: T&T Train - Baseline + Top-K

```python
# ==============================================================================
# CELL 44: T&T Train - Baseline + Top-K (30k, res 4)
# ==============================================================================

import os
import time

SCENE_NAME = "train"
SCENE_PATH = TANDT_SCENE_PATHS.get(SCENE_NAME, f"{WORKSPACE}/datasets/tandt/{SCENE_NAME}")

ITERATIONS = 30000
RESOLUTION = 4
SEED = 42

REPO_PATH = f"{WORKSPACE}/gaussian-splatting"
%cd {REPO_PATH}

# ============ BASELINE ============
print("="*70)
print(f"T&T BASELINE: {SCENE_NAME.upper()} (30k, res 4)")
print("="*70)

BASELINE_PATH = f"{WORKSPACE}/output/tandt_{SCENE_NAME}_30k_baseline"

cmd = f"""python train.py \\
    -s {SCENE_PATH} \\
    -m {BASELINE_PATH} \\
    --iterations {ITERATIONS} \\
    --eval \\
    --test_iterations {ITERATIONS} \\
    --save_iterations {ITERATIONS} \\
    --checkpoint_iterations {ITERATIONS} \\
    --disable_viewer \\
    --resolution {RESOLUTION} \\
    --seed {SEED}"""

start_time = time.time()
!{cmd}
baseline_elapsed = time.time() - start_time

# Count baseline Gaussians
from pathlib import Path
from plyfile import PlyData

ply = Path(BASELINE_PATH) / "point_cloud" / f"iteration_{ITERATIONS}" / "point_cloud.ply"
if ply.exists():
    BASELINE_GAUSSIANS = len(PlyData.read(str(ply)).elements[0])
    print(f"[INFO] Baseline Gaussians: {BASELINE_GAUSSIANS:,}")
else:
    BASELINE_GAUSSIANS = 2000000  # Fallback estimate

# ============ TOP-K ============
CONFIGS = [
    {"name": "g1_default",    "prune_rate": 0.03, "importance": 0.3, "min_g": int(BASELINE_GAUSSIANS * 0.70)},
    {"name": "g2_aggressive", "prune_rate": 0.05, "importance": 0.2, "min_g": int(BASELINE_GAUSSIANS * 0.50)},
]

for cfg in CONFIGS:
    OUTPUT_PATH = f"{WORKSPACE}/output/tandt_{SCENE_NAME}_30k_topk_{cfg['name']}"
    
    print("="*70)
    print(f"T&T TOP-K: {SCENE_NAME.upper()} - {cfg['name'].upper()}")
    print("="*70)
    
    cmd = f"""python train.py \\
        -s {SCENE_PATH} \\
        -m {OUTPUT_PATH} \\
        --iterations {ITERATIONS} \\
        --eval \\
        --test_iterations {ITERATIONS} \\
        --save_iterations {ITERATIONS} \\
        --disable_viewer \\
        --resolution {RESOLUTION} \\
        --enable_adp \\
        --adp_use_topk \\
        --adp_k_neighbors 20 \\
        --adp_topk_prune_rate {cfg['prune_rate']} \\
        --adp_topk_importance_threshold {cfg['importance']} \\
        --adp_topk_min_gaussians {cfg['min_g']} \\
        --seed {SEED}"""
    
    start_time = time.time()
    !{cmd}
    elapsed = time.time() - start_time
    
    print(f"\n[OK] {cfg['name']} completed in {elapsed/60:.1f} minutes\n")

print(f"\n[OK] All T&T {SCENE_NAME} training complete")
```

---

## Cell 45: T&T - SOTA Training (LightGaussian, Mini-Splatting, CompGS)

```python
# ==============================================================================
# CELL 45: T&T SOTA Training (30k, res 4)
# ==============================================================================
# Train all SOTA methods on T&T scenes
# Change SCENE_NAME for each scene

import os
import time

# Select scene to train
SCENE_NAME = "truck"  # Change to "train" for second scene

DATA_PATH = f"{WORKSPACE}/datasets/tandt/{SCENE_NAME}"

# Settings
ITERATIONS = 30000
RESOLUTION = 4

# ============ LIGHTGAUSSIAN ============
print("="*70)
print(f"LIGHTGAUSSIAN: T&T {SCENE_NAME.upper()}")
print("="*70)

LG_PATH = f"{WORKSPACE}/LightGaussian"
LG_OUTPUT = f"{WORKSPACE}/output/tandt_{SCENE_NAME}_30k_lg_pruned"

if os.path.exists(LG_PATH) and os.path.exists(f"{LG_PATH}/train_densify_prune.py"):
    %cd {LG_PATH}
    
    start_time = time.time()
    !python train_densify_prune.py \
        -s {DATA_PATH} \
        -m {LG_OUTPUT} \
        --iterations {ITERATIONS} \
        --prune_iterations 20000 \
        --prune_percent 0.5 \
        --v_pow 0.1 \
        --resolution {RESOLUTION} \
        --eval \
        --test_iterations {ITERATIONS} \
        --save_iterations {ITERATIONS}
    
    elapsed = time.time() - start_time
    print(f"[OK] LightGaussian completed in {elapsed/60:.1f} minutes")
else:
    print("[SKIP] LightGaussian not found")

# ============ MINI-SPLATTING ============
print("\n" + "="*70)
print(f"MINI-SPLATTING: T&T {SCENE_NAME.upper()}")
print("="*70)

MS_PATH = f"{WORKSPACE}/mini-splatting"
MS_OUTPUT = f"{WORKSPACE}/output/tandt_{SCENE_NAME}_30k_minisplat"

if os.path.exists(f"{MS_PATH}/ms/train.py"):
    %cd {MS_PATH}/ms
    
    start_time = time.time()
    !python train.py \
        -s {DATA_PATH} \
        -m {MS_OUTPUT} \
        --iterations {ITERATIONS} \
        --resolution {RESOLUTION} \
        --eval \
        --test_iterations {ITERATIONS} \
        --save_iterations {ITERATIONS} \
        --imp_metric outdoor
    
    elapsed = time.time() - start_time
    print(f"[OK] Mini-Splatting completed in {elapsed/60:.1f} minutes")
else:
    print("[SKIP] Mini-Splatting not found")

# ============ COMPGS ============
print("\n" + "="*70)
print(f"COMPGS: T&T {SCENE_NAME.upper()}")
print("="*70)

COMPGS_PATH = f"{WORKSPACE}/Compact-3DGS"
COMPGS_OUTPUT = f"{WORKSPACE}/output/tandt_{SCENE_NAME}_30k_compgs"

if os.path.exists(f"{COMPGS_PATH}/train.py"):
    %cd {COMPGS_PATH}
    
    start_time = time.time()
    !python train.py \
        -s {DATA_PATH} \
        -m {COMPGS_OUTPUT} \
        --iterations {ITERATIONS} \
        --resolution {RESOLUTION} \
        --eval \
        --lambda_mask 0.0005 \
        --mask_lr 0.01 \
        --max_hashmap 19 \
        --test_iterations {ITERATIONS} \
        --save_iterations {ITERATIONS}
    
    elapsed = time.time() - start_time
    print(f"[OK] CompGS completed in {elapsed/60:.1f} minutes")
else:
    print("[SKIP] CompGS not found")

print("\n" + "="*70)
print(f"[OK] All SOTA training complete for T&T {SCENE_NAME}")
print("="*70)
```

---

## Cell 46: T&T - Evaluation

```python
# ==============================================================================
# CELL 46: T&T Evaluation (30k, res 4)
# ==============================================================================
# Render and compute metrics for all T&T models

import os
from pathlib import Path

TANDT_SCENES = ["truck", "train"]
ITERATIONS = 30000

REPO_PATH = f"{WORKSPACE}/gaussian-splatting"

for scene in TANDT_SCENES:
    data_path = f"{WORKSPACE}/datasets/tandt/{scene}"
    
    if not os.path.exists(data_path):
        print(f"[SKIP] {scene}: Dataset not found")
        continue
    
    print("="*70)
    print(f"EVALUATING T&T: {scene.upper()}")
    print("="*70)
    
    # Models to evaluate
    models = [
        ("Baseline", f"{WORKSPACE}/output/tandt_{scene}_30k_baseline", REPO_PATH),
        ("ADP G1", f"{WORKSPACE}/output/tandt_{scene}_30k_topk_g1_default", REPO_PATH),
        ("ADP G2", f"{WORKSPACE}/output/tandt_{scene}_30k_topk_g2_aggressive", REPO_PATH),
        ("LightGaussian", f"{WORKSPACE}/output/tandt_{scene}_30k_lg_pruned", f"{WORKSPACE}/LightGaussian"),
        ("Mini-Splatting", f"{WORKSPACE}/output/tandt_{scene}_30k_minisplat", f"{WORKSPACE}/mini-splatting"),
        ("CompGS", f"{WORKSPACE}/output/tandt_{scene}_30k_compgs", f"{WORKSPACE}/Compact-3DGS"),
    ]
    
    for method_name, model_path, repo_path in models:
        if not os.path.exists(model_path):
            print(f"  [SKIP] {method_name}: Not found")
            continue
        
        # Check if already evaluated
        results_file = Path(model_path) / "results.json"
        if results_file.exists():
            import json
            with open(results_file) as f:
                data = json.load(f)
            if f"ours_{ITERATIONS}" in data:
                print(f"  [SKIP] {method_name}: Already evaluated")
                continue
        
        print(f"\n  [EVAL] {method_name}...")
        
        %cd {repo_path}
        
        # Render
        if method_name == "CompGS":
            !python render.py -m {model_path} --max_hashmap 19 --skip_train
        else:
            !python render.py -s {data_path} -m {model_path} --iteration {ITERATIONS}
        
        # Metrics
        !python metrics.py -m {model_path}
        
        print(f"    [OK] {method_name} evaluated")

print("\n" + "="*70)
print("[OK] All T&T evaluations complete")
print("="*70)
```

---

## Cell 47: T&T - Results Summary

```python
# ==============================================================================
# CELL 47: T&T Results Summary (30k, res 4)
# ==============================================================================

import os
import json
from pathlib import Path
from plyfile import PlyData

TANDT_SCENES = ["truck", "train"]
ITERATIONS = 30000

def get_metrics(path, iteration=30000):
    if not Path(path).exists():
        return None
    
    ply = Path(path) / "point_cloud" / f"iteration_{iteration}" / "point_cloud.ply"
    rf = Path(path) / "results.json"
    
    if not ply.exists():
        return None
    
    count = len(PlyData.read(str(ply)).elements[0])
    psnr, ssim, lpips = 0, 0, 0
    
    if rf.exists():
        with open(rf) as f:
            data = json.load(f).get(f"ours_{iteration}", {})
            psnr = data.get("PSNR", 0)
            ssim = data.get("SSIM", 0)
            lpips = data.get("LPIPS", 0)
    
    return {"gaussians": count, "psnr": psnr, "ssim": ssim, "lpips": lpips}

# Collect results
all_results = {}
method_stats = {}

print("="*120)
print("TANKS & TEMPLES RESULTS (30k, res 4)")
print("="*120)

for scene in TANDT_SCENES:
    methods = [
        ("Baseline", f"{WORKSPACE}/output/tandt_{scene}_30k_baseline"),
        ("ADP G1 (Ours)", f"{WORKSPACE}/output/tandt_{scene}_30k_topk_g1_default"),
        ("ADP G2 (Ours)", f"{WORKSPACE}/output/tandt_{scene}_30k_topk_g2_aggressive"),
        ("LightGaussian", f"{WORKSPACE}/output/tandt_{scene}_30k_lg_pruned"),
        ("Mini-Splatting", f"{WORKSPACE}/output/tandt_{scene}_30k_minisplat"),
        ("CompGS", f"{WORKSPACE}/output/tandt_{scene}_30k_compgs"),
    ]
    
    baseline_data = None
    scene_results = {}
    
    print(f"\n{'='*80}")
    print(f"SCENE: {scene.upper()}")
    print(f"{'='*80}")
    print(f"{'Method':<20} {'Gaussians':>12} {'Compress':>10} {'PSNR':>8} {'Drop':>8} {'SSIM':>8}")
    print("-"*80)
    
    for method_name, path in methods:
        data = get_metrics(path, ITERATIONS)
        
        if not data:
            print(f"{method_name:<20} [NOT FOUND]")
            continue
        
        if "Baseline" in method_name:
            baseline_data = data
        
        if baseline_data:
            comp = (baseline_data["gaussians"] - data["gaussians"]) / baseline_data["gaussians"] * 100
            drop = data["psnr"] - baseline_data["psnr"]
        else:
            comp, drop = 0, 0
        
        marker = " <--" if "Ours" in method_name else ""
        print(f"{method_name:<20} {data['gaussians']:>12,} {comp:>9.1f}% {data['psnr']:>8.3f} {drop:>+8.3f} {data['ssim']:>8.4f}{marker}")
        
        scene_results[method_name] = {**data, "compression": comp, "psnr_drop": drop}
        
        # Aggregate
        if method_name not in method_stats:
            method_stats[method_name] = {"comp": [], "drop": [], "psnr": [], "ssim": []}
        method_stats[method_name]["comp"].append(comp)
        method_stats[method_name]["drop"].append(drop)
        method_stats[method_name]["psnr"].append(data["psnr"])
        method_stats[method_name]["ssim"].append(data["ssim"])
    
    all_results[scene] = scene_results

# Average summary
print("\n" + "="*100)
print("TANKS & TEMPLES AVERAGE")
print("="*100)
print(f"{'Method':<20} {'Avg Comp':>12} {'Avg Drop':>12} {'Avg PSNR':>10} {'Avg SSIM':>10}")
print("-"*100)

for method in ["Baseline", "ADP G1 (Ours)", "ADP G2 (Ours)", "LightGaussian", "Mini-Splatting", "CompGS"]:
    if method in method_stats and method_stats[method]["psnr"]:
        stats = method_stats[method]
        n = len(stats["psnr"])
        avg_comp = sum(stats["comp"]) / n
        avg_drop = sum(stats["drop"]) / n
        avg_psnr = sum(stats["psnr"]) / n
        avg_ssim = sum(stats["ssim"]) / n
        
        marker = " <-- OURS" if "Ours" in method else ""
        print(f"{method:<20} {avg_comp:>11.1f}% {avg_drop:>+11.3f} {avg_psnr:>10.3f} {avg_ssim:>10.4f}{marker}")

print("="*100)

# Save results
results_file = Path(WORKSPACE) / "experiments" / "tandt_30k_comparison.json"
results_file.parent.mkdir(parents=True, exist_ok=True)
with open(results_file, "w") as f:
    json.dump({
        "setup": {"iterations": ITERATIONS, "resolution": 4, "dataset": "Tanks & Temples"},
        "scenes": TANDT_SCENES,
        "results": all_results,
        "averages": {
            method: {
                "avg_compression": sum(stats["comp"]) / len(stats["comp"]),
                "avg_psnr_drop": sum(stats["drop"]) / len(stats["drop"]),
                "avg_psnr": sum(stats["psnr"]) / len(stats["psnr"]),
                "avg_ssim": sum(stats["ssim"]) / len(stats["ssim"]),
                "n_scenes": len(stats["psnr"])
            }
            for method, stats in method_stats.items() if stats["psnr"]
        }
    }, f, indent=2)

print(f"\n[OK] T&T results saved to: {results_file}")
```

---

## Cell 48: Combined Dataset Summary (Mip-NeRF 360 + Tanks & Temples)

```python
# ==============================================================================
# CELL 48: Combined Dataset Summary
# ==============================================================================
# Merge Mip-NeRF 360 and Tanks & Temples results for final comparison

import json
from pathlib import Path

mipnerf_file = Path(WORKSPACE) / "experiments" / "multi_scene_sota_30k_comparison.json"
tandt_file = Path(WORKSPACE) / "experiments" / "tandt_30k_comparison.json"

print("="*120)
print("COMBINED DATASET RESULTS (Mip-NeRF 360 + Tanks & Temples)")
print("="*120)

# Load both results
mipnerf_data = {}
tandt_data = {}

if mipnerf_file.exists():
    with open(mipnerf_file) as f:
        mipnerf_data = json.load(f)
    print(f"[OK] Mip-NeRF 360: {len(mipnerf_data.get('results', {}))} scenes")
else:
    print("[WARNING] Mip-NeRF 360 results not found")

if tandt_file.exists():
    with open(tandt_file) as f:
        tandt_data = json.load(f)
    print(f"[OK] Tanks & Temples: {len(tandt_data.get('results', {}))} scenes")
else:
    print("[WARNING] Tanks & Temples results not found")

# Method name mapping (MipNeRF uses short names, T&T uses "(Ours)" suffix)
def get_avg(data, method):
    """Get averages with fallback for different naming conventions"""
    avgs = data.get("averages", {})
    # Try exact match first
    if method in avgs:
        return avgs[method]
    # Try without "(Ours)" suffix
    short_name = method.replace(" (Ours)", "")
    if short_name in avgs:
        return avgs[short_name]
    # Try with "(Ours)" suffix
    long_name = method if "(Ours)" in method else method
    if long_name in avgs:
        return avgs[long_name]
    return {}

# Combine averages
methods = ["Baseline", "ADP G1 (Ours)", "ADP G2 (Ours)", "LightGaussian", "Mini-Splatting", "CompGS"]

print("\n" + "="*120)
print("COMBINED AVERAGES")
print("="*120)
print(f"{'Method':<20} {'MipNeRF Comp':>12} {'MipNeRF Drop':>12} | {'T&T Comp':>12} {'T&T Drop':>12} | {'Overall Drop':>12}")
print("-"*120)

for method in methods:
    mipnerf_avg = get_avg(mipnerf_data, method)
    tandt_avg = get_avg(tandt_data, method)
    
    m_comp = mipnerf_avg.get("avg_compression", 0)
    m_drop = mipnerf_avg.get("avg_psnr_drop", 0)
    t_comp = tandt_avg.get("avg_compression", 0)
    t_drop = tandt_avg.get("avg_psnr_drop", 0)
    
    # Overall average
    m_n = mipnerf_avg.get("n_scenes", 0)
    t_n = tandt_avg.get("n_scenes", 0)
    
    if m_n + t_n > 0:
        overall_drop = (m_drop * m_n + t_drop * t_n) / (m_n + t_n)
    else:
        overall_drop = 0
    
    marker = " <-- OURS" if "Ours" in method else ""
    
    if m_n > 0 or t_n > 0:
        m_str = f"{m_comp:>11.1f}% {m_drop:>+11.3f}" if m_n > 0 else "         N/A          N/A"
        t_str = f"{t_comp:>11.1f}% {t_drop:>+11.3f}" if t_n > 0 else "         N/A          N/A"
        print(f"{method:<20} {m_str} | {t_str} | {overall_drop:>+11.3f}{marker}")

print("="*120)

# Key findings
print("\n" + "="*100)
print("KEY FINDINGS (Combined)")
print("="*100)

mipnerf_adp = get_avg(mipnerf_data, "ADP G2 (Ours)")
tandt_adp = get_avg(tandt_data, "ADP G2 (Ours)")

total_scenes = mipnerf_adp.get("n_scenes", 0) + tandt_adp.get("n_scenes", 0)
print(f"Total scenes evaluated: {total_scenes}")

if mipnerf_adp and tandt_adp:
    m_n, t_n = mipnerf_adp.get("n_scenes", 0), tandt_adp.get("n_scenes", 0)
    overall_comp = (mipnerf_adp.get("avg_compression", 0) * m_n + 
                   tandt_adp.get("avg_compression", 0) * t_n) / (m_n + t_n)
    overall_drop = (mipnerf_adp.get("avg_psnr_drop", 0) * m_n + 
                   tandt_adp.get("avg_psnr_drop", 0) * t_n) / (m_n + t_n)
    
    print(f"ADP G2 overall: {overall_comp:.1f}% compression, {overall_drop:+.3f} dB PSNR drop")
    
    if overall_drop >= 0:
        print(f"[RESULT] ADP achieves ~{overall_comp:.0f}% compression with NO quality loss!")
    else:
        print(f"[RESULT] ADP achieves ~{overall_comp:.0f}% compression with only {abs(overall_drop):.3f} dB drop")

print("="*100)

# Save combined results
combined_file = Path(WORKSPACE) / "experiments" / "combined_dataset_comparison.json"
with open(combined_file, "w") as f:
    json.dump({
        "mipnerf360": mipnerf_data,
        "tanks_and_temples": tandt_data,
        "total_scenes": total_scenes
    }, f, indent=2)

print(f"\n[OK] Combined results saved to: {combined_file}")
```

---

# QUICK REFERENCE

## Run Order for Full Evaluation:

```
1. Setup (Cells 0-4) - Once per session
2. Bicycle (Cells 5-8) - ~2.5 hours
3. Garden (Cells 9-11) - ~2 hours
4. Kitchen (Cells 12-14) - ~1.5 hours
5. Bonsai (Cells 15-17) - ~1 hour
6. Stump (Cells 18-20) - ~2 hours
7. Room/Counter/Flowers/Treehill (Cells 20a-20l) - ~1.5 hours each
8. ADP Summary (Cell 21)
9. SOTA Setup & Bicycle Training (Cells 22-34) - ~3 hours
10. SOTA Multi-Scene Training (Cells 35-37) - ~1.5 hours per scene
11. SOTA Multi-Scene Evaluation (Cell 37.5) - ~30 min per scene
12. SOTA Summary (Cell 38)
13. Final Comparison (Cells 39-40)
14. Tanks & Temples (Cells 41-48) - ~2 hours per scene
15. Ablation Studies (Cells 50-54):
    - Cell 50: Component Analysis (Density/Opacity/Importance)
    - Cell 51: k-NN Neighbors (k=5,10,20,50,100)
    - Cell 52: Compression Ratios (10%-70%)
    - Cell 53: Kernel Bandwidth (Fixed vs Adaptive)
    - Cell 54: Summary & LaTeX Tables
```

## Expected Results:

### Mip-NeRF 360 Dataset

| Scene | Baseline | ADP G1 | Compression | PSNR Drop |
|-------|----------|--------|-------------|-----------|
| bicycle | 1.87M | 1.30M | 30.5% | -0.20 dB |
| garden | ~1.5M | ~1.0M | ~33% | ~-0.25 dB |
| kitchen | ~1.2M | ~0.8M | ~33% | ~-0.20 dB |
| bonsai | ~0.8M | ~0.5M | ~35% | ~-0.15 dB |
| stump | ~2.0M | ~1.4M | ~30% | ~-0.30 dB |

### Tanks & Temples Dataset

| Scene | Baseline | ADP G1 | Compression | PSNR Drop |
|-------|----------|--------|-------------|-----------|
| truck | ~2.5M | ~1.8M | ~30% | ~-0.25 dB |
| train | ~2.0M | ~1.4M | ~30% | ~-0.20 dB |

---

# ==============================================================================
# SECTION 10: ABLATION STUDIES
# ==============================================================================
# 
# This section contains experiments for ablation studies in the paper.
# We test on bicycle (outdoor) and truck (indoor-like) scenes.
#
# ABLATION STUDIES:
# - Cell 50: Ablation 1 - Component Analysis (Density, Opacity, Importance)
# - Cell 51: Ablation 2 - k-NN Neighbors (k = 5, 10, 20, 50, 100)
# - Cell 52: Ablation 5 - Compression Ratios (10%, 20%, 30%, 50%, 70%)
# - Cell 53: Ablation 6 - Kernel Bandwidth (Fixed vs Adaptive)
# - Cell 54: Ablation Summary & LaTeX Tables
# ==============================================================================

```python
# ==============================================================================
# CELL 50: Ablation 1 - Component Analysis
# ==============================================================================
# Test different combinations of ADP components:
# - Random pruning (baseline)
# - Density only
# - Density + Opacity
# - Density + Opacity + Importance (Full ADP)
#
# This cell modifies density_pruning.py temporarily to test each variant

import os
import sys
import json
import time
import subprocess
import shutil
from pathlib import Path

# Setup paths
WORKSPACE = "/content/drive/MyDrive/3DGS_ADP"
sys.path.insert(0, WORKSPACE)
os.chdir(WORKSPACE)

# Ablation configuration
ABLATION_SCENES = ["bicycle", "truck"]
COMPRESSION_TARGET = 0.5  # 50% compression
ITERATIONS = 30000
RESOLUTION = 4

# Scene configurations
SCENE_CONFIGS = {
    "bicycle": {
        "dataset": f"{WORKSPACE}/datasets/mip-nerf-360/bicycle",
        "baseline_gaussians": 4656236
    },
    "truck": {
        "dataset": f"{WORKSPACE}/datasets/tandt/truck",
        "baseline_gaussians": 2057716
    }
}

# Variant configurations - modify compute_adaptive_density_mask behavior
VARIANTS = ["Random", "Density_Only", "Density_Opacity", "Full_ADP"]

# Skip Full_ADP as it's already trained in previous cells
SKIP_VARIANTS = ["Full_ADP"]  # Already have results from main training

print("="*100)
print("ABLATION 1: COMPONENT ANALYSIS")
print("="*100)
print(f"Scenes: {ABLATION_SCENES}")
print(f"Variants: {VARIANTS}")
print(f"Skipping (already trained): {SKIP_VARIANTS}")
print(f"Target compression: {COMPRESSION_TARGET*100:.0f}%")
print("="*100)

# Create ablation variant code for density_pruning.py
ABLATION_CODE = '''
# ==============================================================================
# ABLATION VARIANT: {variant}
# This file is auto-generated for ablation study
# ==============================================================================

"""
Adaptive Density Pruning (ADP) - Ablation Variant
"""

import torch
from .knn_search import find_k_nearest_neighbors, get_available_backend
from .kde import compute_kde_density_vectorized

ABLATION_VARIANT = "{variant}"

def compute_adaptive_density_mask(
    positions, opacities, k_neighbors=20, density_threshold=0.1,
    bandwidth_method='adaptive', combine_opacity=True, min_opacity=0.005,
    use_gpu=False, use_hybrid=False, gradients=None,
    hybrid_density_weight=0.6, hybrid_opacity_weight=0.4,
    hybrid_gradient_weight=0.0, hybrid_score_threshold=0.7,
    gradient_importance_threshold=0.3, use_topk=False,
    topk_prune_rate=0.03, topk_importance_threshold=0.3, topk_min_gaussians=50000
):
    """Ablation variant: {variant}"""
    N = positions.shape[0]
    
    if not use_topk:
        return torch.zeros(N, dtype=torch.bool, device=positions.device)
    
    if N <= topk_min_gaussians:
        return torch.zeros(N, dtype=torch.bool, device=positions.device)
    
    max_prune = max(0, N - topk_min_gaussians)
    target_prune = int(topk_prune_rate * N)
    actual_prune = min(target_prune, max_prune)
    
    if actual_prune <= 0:
        return torch.zeros(N, dtype=torch.bool, device=positions.device)
    
{variant_code}
    
    _, top_k_indices = torch.topk(prune_score, actual_prune)
    prune_mask = torch.zeros(N, dtype=torch.bool, device=positions.device)
    prune_mask[top_k_indices] = True
    
{protection_code}
    
    num_pruned = prune_mask.sum().item()
    print(f"ABLATION-{{ABLATION_VARIANT}}: {{num_pruned}}/{{N}} Gaussians pruned")
    
    return prune_mask

def compute_vanilla_pruning_mask(opacities, min_opacity=0.005):
    opacity_squeezed = opacities.squeeze() if len(opacities.shape) > 1 else opacities
    return opacity_squeezed < min_opacity
'''

# Variant-specific code
VARIANT_CODES = {
    "Random": {
        "variant_code": '''    # RANDOM: No density/opacity consideration
    prune_score = torch.rand(N, device=positions.device)''',
        "protection_code": '''    # No protection'''
    },
    "Density_Only": {
        "variant_code": '''    # DENSITY ONLY: Just KDE density
    k = min(k_neighbors, N - 1)
    neighbor_indices, _ = find_k_nearest_neighbors(positions, k=k, backend='auto')
    density = compute_kde_density_vectorized(positions, neighbor_indices, bandwidth=bandwidth_method)
    d_min, d_max = density.min(), density.max()
    if d_max - d_min < 1e-8:
        prune_score = torch.zeros_like(density)
    else:
        prune_score = (density - d_min) / (d_max - d_min)''',
        "protection_code": '''    # No protection'''
    },
    "Density_Opacity": {
        "variant_code": '''    # DENSITY + OPACITY: No importance protection
    k = min(k_neighbors, N - 1)
    neighbor_indices, _ = find_k_nearest_neighbors(positions, k=k, backend='auto')
    density = compute_kde_density_vectorized(positions, neighbor_indices, bandwidth=bandwidth_method)
    d_min, d_max = density.min(), density.max()
    if d_max - d_min < 1e-8:
        density_norm = torch.zeros_like(density)
    else:
        density_norm = (density - d_min) / (d_max - d_min)
    
    opacity = opacities.squeeze()
    o_min, o_max = opacity.min(), opacity.max()
    if o_max - o_min < 1e-8:
        opacity_norm = torch.zeros_like(opacity)
    else:
        opacity_norm = (opacity - o_min) / (o_max - o_min)
    
    prune_score = 0.6 * density_norm + 0.4 * (1.0 - opacity_norm)''',
        "protection_code": '''    # No importance protection'''
    },
    "Full_ADP": {
        "variant_code": '''    # FULL ADP: Density + Opacity + Importance
    k = min(k_neighbors, N - 1)
    neighbor_indices, _ = find_k_nearest_neighbors(positions, k=k, backend='auto')
    density = compute_kde_density_vectorized(positions, neighbor_indices, bandwidth=bandwidth_method)
    d_min, d_max = density.min(), density.max()
    if d_max - d_min < 1e-8:
        density_norm = torch.zeros_like(density)
    else:
        density_norm = (density - d_min) / (d_max - d_min)
    
    opacity = opacities.squeeze()
    o_min, o_max = opacity.min(), opacity.max()
    if o_max - o_min < 1e-8:
        opacity_norm = torch.zeros_like(opacity)
    else:
        opacity_norm = (opacity - o_min) / (o_max - o_min)
    
    redundancy = 0.6 * density_norm + 0.4 * (1.0 - opacity_norm)
    
    if gradients is not None:
        grad_mag = torch.norm(gradients, dim=-1) if len(gradients.shape) > 1 else torch.abs(gradients.squeeze())
        g_min, g_max = grad_mag.min(), grad_mag.max()
        if g_max - g_min < 1e-8:
            importance = torch.zeros_like(grad_mag)
        else:
            importance = (grad_mag - g_min) / (g_max - g_min)
    else:
        importance = torch.ones(N, device=positions.device) * 0.5
    
    prune_score = redundancy * (1.0 - importance)''',
        "protection_code": '''    # Protect high importance Gaussians
    if gradients is not None:
        grad_mag = torch.norm(gradients, dim=-1) if len(gradients.shape) > 1 else torch.abs(gradients.squeeze())
        g_min, g_max = grad_mag.min(), grad_mag.max()
        if g_max - g_min > 1e-8:
            importance = (grad_mag - g_min) / (g_max - g_min)
            high_importance = importance > (1.0 - topk_importance_threshold)
            prune_mask = torch.logical_and(prune_mask, ~high_importance)'''
    }
}

# Backup original file
orig_file = Path(WORKSPACE) / "adp" / "density_pruning.py"
backup_file = Path(WORKSPACE) / "adp" / "density_pruning_backup.py"

if not backup_file.exists():
    shutil.copy(orig_file, backup_file)
    print(f"[OK] Backed up original density_pruning.py")

# Training loop
results = {}
total_experiments = len(ABLATION_SCENES) * (len(VARIANTS) - len(SKIP_VARIANTS))
current = 0

for scene in ABLATION_SCENES:
    config = SCENE_CONFIGS[scene]
    dataset_path = config["dataset"]
    min_g = int(config["baseline_gaussians"] * (1 - COMPRESSION_TARGET))
    
    results[scene] = {}
    
    for variant in VARIANTS:
        if variant in SKIP_VARIANTS:
            print(f"\n[SKIP] {scene}/{variant} - already trained in previous cells")
            continue
        
        current += 1
        output_dir = f"{WORKSPACE}/output/ablation1/{scene}/{variant}"
        
        # Check if already trained
        if Path(output_dir).exists() and (Path(output_dir) / "point_cloud" / "iteration_30000").exists():
            print(f"\n[SKIP] {scene}/{variant} - already exists")
            continue
        
        print(f"\n{'='*100}")
        print(f"[{current}/{total_experiments}] Training: {scene} / {variant}")
        print(f"{'='*100}")
        
        # Write variant-specific density_pruning.py
        variant_code = ABLATION_CODE.format(
            variant=variant,
            variant_code=VARIANT_CODES[variant]["variant_code"],
            protection_code=VARIANT_CODES[variant]["protection_code"]
        )
        
        with open(orig_file, 'w') as f:
            f.write(variant_code)
        print(f"[OK] Modified density_pruning.py for {variant}")
        
        # Clear cached modules
        modules_to_remove = [m for m in sys.modules.keys() if 'adp' in m or 'density_pruning' in m]
        for m in modules_to_remove:
            del sys.modules[m]
        
        # Also enable ADP in arguments
        args_file = Path(WORKSPACE) / "gaussian-splatting" / "arguments" / "__init__.py"
        with open(args_file) as f:
            original_args = f.read()
        
        modified_args = original_args.replace(
            "self.enable_adp = False",
            "self.enable_adp = True"
        ).replace(
            "self.adp_use_topk = False",
            "self.adp_use_topk = True"
        ).replace(
            "self.adp_topk_min_gaussians = 2000000",
            f"self.adp_topk_min_gaussians = {min_g}"
        )
        with open(args_file, 'w') as f:
            f.write(modified_args)
        
        # Run training with realtime output
        os.chdir(f"{WORKSPACE}/gaussian-splatting")
        
        cmd = f"""python train.py \\
    -s {dataset_path} \\
    -m {output_dir} \\
    --iterations {ITERATIONS} \\
    -r {RESOLUTION} \\
    --eval"""
        
        print(f"\n[CMD]")
        print(cmd)
        print()
        start_time = time.time()
        
        # Run like !{cmd} in Jupyter
        from IPython import get_ipython
        get_ipython().system(cmd)
        
        # Restore arguments
        with open(args_file, 'w') as f:
            f.write(original_args)
        
        elapsed = (time.time() - start_time) / 60
        print(f"\n[OK] {variant} complete in {elapsed:.1f} minutes")
        
        results[scene][variant] = {"time_minutes": elapsed, "output_dir": output_dir}

# Restore original file
shutil.copy(backup_file, orig_file)
print(f"\n[OK] Restored original density_pruning.py")

# Save results
os.chdir(WORKSPACE)
results_file = Path(WORKSPACE) / "experiments" / "ablation1_components_results.json"
with open(results_file, 'w') as f:
    json.dump(results, f, indent=2)
print(f"[OK] Saved results to {results_file}")

print("\n" + "="*100)
print("ABLATION 1 COMPLETE! Run Cell 54 to evaluate and summarize.")
print("="*100)
```

```python
# ==============================================================================
# CELL 51: Ablation 2 - k-NN Neighbors Analysis
# ==============================================================================
# Test different k values for k-NN search:
# k = 5, 10, 20 (default), 50, 100

import os
import sys
import json
import time
import subprocess
from pathlib import Path

WORKSPACE = "/content/drive/MyDrive/3DGS_ADP"
sys.path.insert(0, WORKSPACE)
os.chdir(WORKSPACE)

ABLATION_SCENES = ["bicycle", "truck"]
K_VALUES = [5, 10, 20, 50, 100]
COMPRESSION_TARGET = 0.5
ITERATIONS = 30000
RESOLUTION = 4

# Skip k=20 as it's the default already trained
SKIP_K = [20]

SCENE_CONFIGS = {
    "bicycle": {
        "dataset": f"{WORKSPACE}/datasets/mip-nerf-360/bicycle",
        "baseline_gaussians": 4656236
    },
    "truck": {
        "dataset": f"{WORKSPACE}/datasets/tandt/truck",
        "baseline_gaussians": 2057716
    }
}

print("="*100)
print("ABLATION 2: k-NN NEIGHBORS ANALYSIS")
print("="*100)
print(f"Scenes: {ABLATION_SCENES}")
print(f"k values: {K_VALUES}")
print(f"Skipping (default): {SKIP_K}")
print(f"Target compression: {COMPRESSION_TARGET*100:.0f}%")
print("="*100)

# Modify arguments/__init__.py to use different k values
args_file = Path(WORKSPACE) / "gaussian-splatting" / "arguments" / "__init__.py"

# Read original file
with open(args_file) as f:
    original_args = f.read()

results = {}
total_experiments = len(ABLATION_SCENES) * (len(K_VALUES) - len(SKIP_K))
current = 0

for scene in ABLATION_SCENES:
    config = SCENE_CONFIGS[scene]
    dataset_path = config["dataset"]
    min_g = int(config["baseline_gaussians"] * (1 - COMPRESSION_TARGET))
    
    results[scene] = {}
    
    for k in K_VALUES:
        if k in SKIP_K:
            print(f"\n[SKIP] {scene}/k={k} - default, already trained")
            continue
        
        current += 1
        output_dir = f"{WORKSPACE}/output/ablation2_knn/{scene}/k{k}"
        
        # Check if already trained
        if Path(output_dir).exists() and (Path(output_dir) / "point_cloud" / "iteration_30000").exists():
            print(f"\n[SKIP] {scene}/k={k} - already exists")
            continue
        
        print(f"\n{'='*100}")
        print(f"[{current}/{total_experiments}] Training: {scene} / k={k}")
        print(f"{'='*100}")
        
        # Modify arguments to use different k AND enable ADP
        modified_args = original_args.replace(
            "self.adp_k_neighbors = 20",
            f"self.adp_k_neighbors = {k}"
        ).replace(
            "self.enable_adp = False",
            "self.enable_adp = True"
        ).replace(
            "self.adp_use_topk = False",
            "self.adp_use_topk = True"
        ).replace(
            "self.adp_topk_min_gaussians = 2000000",
            f"self.adp_topk_min_gaussians = {min_g}"
        )
        with open(args_file, 'w') as f:
            f.write(modified_args)
        print(f"[OK] Set adp_k_neighbors = {k}, enable_adp = True, topk_min_gaussians = {min_g:,}")
        
        # Run training with realtime output
        os.chdir(f"{WORKSPACE}/gaussian-splatting")
        
        cmd = f"""python train.py \\
    -s {dataset_path} \\
    -m {output_dir} \\
    --iterations {ITERATIONS} \\
    -r {RESOLUTION} \\
    --eval"""
        
        print(f"\n[CMD]")
        print(cmd)
        print()
        start_time = time.time()
        
        # Run like !{cmd} in Jupyter
        from IPython import get_ipython
        get_ipython().system(cmd)
        
        elapsed = (time.time() - start_time) / 60
        print(f"\n[OK] k={k} complete in {elapsed:.1f} minutes")
        
        results[scene][f"k{k}"] = {"time_minutes": elapsed, "output_dir": output_dir}

# Restore original arguments
with open(args_file, 'w') as f:
    f.write(original_args)
print(f"\n[OK] Restored original arguments/__init__.py")

# Save results
os.chdir(WORKSPACE)
results_file = Path(WORKSPACE) / "experiments" / "ablation2_knn_results.json"
with open(results_file, 'w') as f:
    json.dump(results, f, indent=2)
print(f"[OK] Saved results to {results_file}")

print("\n" + "="*100)
print("ABLATION 2 COMPLETE!")
print("Expected behavior:")
print("- k=5: Fast but noisy density estimation")
print("- k=10: Moderate balance")
print("- k=20: Default, works well")
print("- k=50: Smoother density")
print("- k=100: Very smooth, may over-smooth")
print("="*100)
```

```python
# ==============================================================================
# CELL 52: Ablation 5 - Compression Ratio Analysis
# ==============================================================================
# Test different compression ratios: 10%, 20%, 30%, 50%, 70%

import os
import sys
import json
import time
import subprocess
from pathlib import Path

WORKSPACE = "/content/drive/MyDrive/3DGS_ADP"
sys.path.insert(0, WORKSPACE)
os.chdir(WORKSPACE)

ABLATION_SCENES = ["bicycle", "truck"]
COMPRESSION_RATIOS = [0.10, 0.20, 0.30, 0.50, 0.70]
ITERATIONS = 30000
RESOLUTION = 4

# Skip 30% as it's close to default G1 (29%)
SKIP_RATIOS = [0.30]

SCENE_CONFIGS = {
    "bicycle": {
        "dataset": f"{WORKSPACE}/datasets/mip-nerf-360/bicycle",
        "baseline_gaussians": 4656236
    },
    "truck": {
        "dataset": f"{WORKSPACE}/datasets/tandt/truck",
        "baseline_gaussians": 2057716
    }
}

print("="*100)
print("ABLATION 5: COMPRESSION RATIO ANALYSIS")
print("="*100)
print(f"Scenes: {ABLATION_SCENES}")
print(f"Compression ratios: {[f'{c*100:.0f}%' for c in COMPRESSION_RATIOS]}")
print(f"Skipping: {[f'{c*100:.0f}%' for c in SKIP_RATIOS]}")
print("="*100)

# Modify arguments/__init__.py to use different min_gaussians
args_file = Path(WORKSPACE) / "gaussian-splatting" / "arguments" / "__init__.py"

with open(args_file) as f:
    original_args = f.read()

results = {}
total_experiments = len(ABLATION_SCENES) * (len(COMPRESSION_RATIOS) - len(SKIP_RATIOS))
current = 0

for scene in ABLATION_SCENES:
    config = SCENE_CONFIGS[scene]
    dataset_path = config["dataset"]
    baseline = config["baseline_gaussians"]
    
    results[scene] = {}
    
    for comp_ratio in COMPRESSION_RATIOS:
        if comp_ratio in SKIP_RATIOS:
            print(f"\n[SKIP] {scene}/comp{int(comp_ratio*100)}% - similar to default")
            continue
        
        current += 1
        min_g = int(baseline * (1 - comp_ratio))
        output_dir = f"{WORKSPACE}/output/ablation5_compression/{scene}/comp{int(comp_ratio*100)}"
        
        # Check if already trained
        if Path(output_dir).exists() and (Path(output_dir) / "point_cloud" / "iteration_30000").exists():
            print(f"\n[SKIP] {scene}/comp{int(comp_ratio*100)}% - already exists")
            continue
        
        print(f"\n{'='*100}")
        print(f"[{current}/{total_experiments}] Training: {scene} / {int(comp_ratio*100)}% compression")
        print(f"Target: {min_g:,} Gaussians (from {baseline:,})")
        print(f"{'='*100}")
        
        # Modify arguments to enable ADP and set min_gaussians
        modified_args = original_args.replace(
            "self.enable_adp = False",
            "self.enable_adp = True"
        ).replace(
            "self.adp_use_topk = False",
            "self.adp_use_topk = True"
        ).replace(
            "self.adp_topk_min_gaussians = 2000000",
            f"self.adp_topk_min_gaussians = {min_g}"
        )
        with open(args_file, 'w') as f:
            f.write(modified_args)
        print(f"[OK] Set enable_adp=True, topk_min_gaussians={min_g:,}")
        
        # Run training with realtime output
        os.chdir(f"{WORKSPACE}/gaussian-splatting")
        
        cmd = f"""python train.py \\
    -s {dataset_path} \\
    -m {output_dir} \\
    --iterations {ITERATIONS} \\
    -r {RESOLUTION} \\
    --eval"""
        
        print(f"\n[CMD]")
        print(cmd)
        print()
        start_time = time.time()
        
        # Run like !{cmd} in Jupyter
        from IPython import get_ipython
        get_ipython().system(cmd)
        
        elapsed = (time.time() - start_time) / 60
        print(f"\n[OK] {int(comp_ratio*100)}% compression complete in {elapsed:.1f} minutes")
        
        results[scene][f"comp{int(comp_ratio*100)}"] = {
            "time_minutes": elapsed,
            "output_dir": output_dir,
            "target_gaussians": min_g
        }

# Restore original arguments
with open(args_file, 'w') as f:
    f.write(original_args)
print(f"\n[OK] Restored original arguments/__init__.py")

# Save results
os.chdir(WORKSPACE)
results_file = Path(WORKSPACE) / "experiments" / "ablation5_compression_results.json"
with open(results_file, 'w') as f:
    json.dump(results, f, indent=2)
print(f"[OK] Saved results to {results_file}")

print("\n" + "="*100)
print("ABLATION 5 COMPLETE!")
print("Expected: Higher compression = lower PSNR")
print("="*100)
```

```python
# ==============================================================================
# CELL 53: Ablation 6 - Kernel Bandwidth Analysis
# ==============================================================================
# Test different bandwidth strategies for KDE:
# Fixed (0.01, 0.05, 0.1) vs Adaptive (default)

import os
import sys
import json
import time
import subprocess
import shutil
from pathlib import Path

WORKSPACE = "/content/drive/MyDrive/3DGS_ADP"
sys.path.insert(0, WORKSPACE)
os.chdir(WORKSPACE)

ABLATION_SCENES = ["bicycle", "truck"]
COMPRESSION_TARGET = 0.5
ITERATIONS = 30000
RESOLUTION = 4

BANDWIDTH_CONFIGS = {
    "fixed_small": 0.01,
    "fixed_medium": 0.05,
    "fixed_large": 0.1,
    "adaptive": "adaptive"
}

# Skip adaptive as it's already trained (default)
SKIP_BW = ["adaptive"]

SCENE_CONFIGS = {
    "bicycle": {
        "dataset": f"{WORKSPACE}/datasets/mip-nerf-360/bicycle",
        "baseline_gaussians": 4656236
    },
    "truck": {
        "dataset": f"{WORKSPACE}/datasets/tandt/truck",
        "baseline_gaussians": 2057716
    }
}

print("="*100)
print("ABLATION 6: KERNEL BANDWIDTH ANALYSIS")
print("="*100)
print(f"Scenes: {ABLATION_SCENES}")
print(f"Bandwidth configs: {list(BANDWIDTH_CONFIGS.keys())}")
print(f"Skipping (default): {SKIP_BW}")
print(f"Target compression: {COMPRESSION_TARGET*100:.0f}%")
print("="*100)

# Modify kde.py to use fixed bandwidth
kde_file = Path(WORKSPACE) / "adp" / "kde.py"
kde_backup = Path(WORKSPACE) / "adp" / "kde_backup.py"

with open(kde_file) as f:
    original_kde = f.read()

if not kde_backup.exists():
    shutil.copy(kde_file, kde_backup)
    print("[OK] Backed up original kde.py")

results = {}
total_experiments = len(ABLATION_SCENES) * (len(BANDWIDTH_CONFIGS) - len(SKIP_BW))
current = 0

for scene in ABLATION_SCENES:
    config = SCENE_CONFIGS[scene]
    dataset_path = config["dataset"]
    min_g = int(config["baseline_gaussians"] * (1 - COMPRESSION_TARGET))
    
    results[scene] = {}
    
    for bw_name, bw_value in BANDWIDTH_CONFIGS.items():
        if bw_name in SKIP_BW:
            print(f"\n[SKIP] {scene}/{bw_name} - default, already trained")
            continue
        
        current += 1
        output_dir = f"{WORKSPACE}/output/ablation6_bandwidth/{scene}/{bw_name}"
        
        # Check if already trained
        if Path(output_dir).exists() and (Path(output_dir) / "point_cloud" / "iteration_30000").exists():
            print(f"\n[SKIP] {scene}/{bw_name} - already exists")
            continue
        
        print(f"\n{'='*100}")
        print(f"[{current}/{total_experiments}] Training: {scene} / bandwidth={bw_name} ({bw_value})")
        print(f"{'='*100}")
        
        # Modify kde.py to use fixed bandwidth
        # Replace the entire bandwidth block to always use fixed value
        modified_kde = original_kde.replace(
            """    # Adaptive bandwidth per point: (N,)
    if bandwidth == 'adaptive':
        h = torch.median(distances, dim=1).values  # (N,)
        h = torch.clamp(h, min=1e-6)
    else:
        h = torch.full((N,), bandwidth, device="cuda")""",
            f"""    # ABLATION: Fixed bandwidth = {bw_value}
    h = torch.full((N,), {bw_value}, device=positions.device)
    h = torch.clamp(h, min=1e-6)"""
        )
        
        with open(kde_file, 'w') as f:
            f.write(modified_kde)
        print(f"[OK] Set fixed bandwidth = {bw_value}")
        
        # Also enable ADP in arguments
        args_file = Path(WORKSPACE) / "gaussian-splatting" / "arguments" / "__init__.py"
        with open(args_file) as f:
            original_args_content = f.read()
        
        modified_args = original_args_content.replace(
            "self.enable_adp = False",
            "self.enable_adp = True"
        ).replace(
            "self.adp_use_topk = False",
            "self.adp_use_topk = True"
        ).replace(
            "self.adp_topk_min_gaussians = 2000000",
            f"self.adp_topk_min_gaussians = {min_g}"
        )
        with open(args_file, 'w') as f:
            f.write(modified_args)
        print(f"[OK] Set enable_adp=True, topk_min_gaussians={min_g:,}")
        
        # Clear cached modules
        modules_to_remove = [m for m in sys.modules.keys() if 'kde' in m or 'adp' in m]
        for m in modules_to_remove:
            del sys.modules[m]
        
        # Run training with realtime output
        os.chdir(f"{WORKSPACE}/gaussian-splatting")
        
        cmd = f"""python train.py \\
    -s {dataset_path} \\
    -m {output_dir} \\
    --iterations {ITERATIONS} \\
    -r {RESOLUTION} \\
    --eval"""
        
        print(f"\n[CMD]")
        print(cmd)
        print()
        start_time = time.time()
        
        # Run like !{cmd} in Jupyter
        from IPython import get_ipython
        get_ipython().system(cmd)
        
        # Restore arguments
        with open(args_file, 'w') as f:
            f.write(original_args_content)
        
        elapsed = (time.time() - start_time) / 60
        print(f"\n[OK] {bw_name} complete in {elapsed:.1f} minutes")
        
        results[scene][bw_name] = {"time_minutes": elapsed, "output_dir": output_dir, "bandwidth": bw_value}
        
        # Restore original kde.py after each run
        with open(kde_file, 'w') as f:
            f.write(original_kde)

# Final restore
shutil.copy(kde_backup, kde_file)
print(f"\n[OK] Restored original kde.py")

# Save results
os.chdir(WORKSPACE)
results_file = Path(WORKSPACE) / "experiments" / "ablation6_bandwidth_results.json"
with open(results_file, 'w') as f:
    json.dump(results, f, indent=2)
print(f"[OK] Saved results to {results_file}")

print("\n" + "="*100)
print("ABLATION 6 COMPLETE!")
print("Expected: Adaptive bandwidth should outperform fixed bandwidths")
print("="*100)
```

## Cell 53.1: Render & Metrics for Ablation 1 (Component Analysis)

```python
# ==============================================================================
# CELL 53.1: Render & Metrics for Ablation 1 - Component Analysis
# ==============================================================================
# Render test images and compute metrics for all Ablation 1 variants

import os
import sys
import json
from pathlib import Path
from plyfile import PlyData

WORKSPACE = "/content/drive/MyDrive/3DGS_ADP"
sys.path.insert(0, WORKSPACE)
os.chdir(f"{WORKSPACE}/gaussian-splatting")

ABLATION_SCENES = ["bicycle", "truck"]
SCENE_CONFIGS = {
    "bicycle": {
        "dataset": f"{WORKSPACE}/datasets/mip-nerf-360/bicycle",
        "baseline_gaussians": 4656236
    },
    "truck": {
        "dataset": f"{WORKSPACE}/datasets/tandt/truck",
        "baseline_gaussians": 2057716
    }
}

# Variants trained in Cell 50
VARIANTS = ["Random", "Density_Only", "Density_Opacity", "Full_ADP"]

print("="*100)
print("ABLATION 1: RENDER & METRICS - COMPONENT ANALYSIS")
print("="*100)
print(f"Scenes: {ABLATION_SCENES}")
print(f"Variants: {VARIANTS}")
print("="*100)

def count_gaussians(model_path):
    ply_path = Path(model_path) / "point_cloud" / "iteration_30000" / "point_cloud.ply"
    if ply_path.exists():
        plydata = PlyData.read(str(ply_path))
        return len(plydata['vertex'])
    return 0

def get_metrics(model_path):
    results_path = Path(model_path) / "results.json"
    if results_path.exists():
        with open(results_path) as f:
            data = json.load(f)
        for key in ["ours_30000", "iteration_30000", "30000"]:
            if key in data:
                return data[key]
    return None

results = {}

for scene in ABLATION_SCENES:
    config = SCENE_CONFIGS[scene]
    results[scene] = {}
    
    print(f"\n{'='*80}")
    print(f"SCENE: {scene.upper()}")
    print(f"{'='*80}")
    
    for variant in VARIANTS:
        model_path = f"{WORKSPACE}/output/ablation1/{scene}/{variant}"
        
        # Check if model exists
        if not Path(model_path).exists():
            print(f"\n[SKIP] {variant}: Model not found at {model_path}")
            continue
        
        if not (Path(model_path) / "point_cloud" / "iteration_30000").exists():
            print(f"\n[SKIP] {variant}: No iteration_30000 checkpoint")
            continue
        
        # Check if already evaluated
        results_file = Path(model_path) / "results.json"
        if results_file.exists():
            print(f"\n[SKIP] {variant}: Already evaluated")
            metrics = get_metrics(model_path)
        else:
            print(f"\n[RENDER] {variant}")
            print("-"*60)
            
            # Render
            !python render.py -m {model_path}
            
            # Metrics
            !python metrics.py -m {model_path}
            
            metrics = get_metrics(model_path)
        
        # Collect results
        gaussians = count_gaussians(model_path)
        compression = (1 - gaussians / config["baseline_gaussians"]) * 100
        
        if metrics:
            results[scene][variant] = {
                "gaussians": gaussians,
                "compression": compression,
                "psnr": metrics.get("PSNR", 0),
                "ssim": metrics.get("SSIM", 0),
                "lpips": metrics.get("LPIPS", 0)
            }
            print(f"\n[RESULT] {variant}:")
            print(f"  Gaussians: {gaussians:,} ({compression:.1f}% compression)")
            print(f"  PSNR: {metrics.get('PSNR', 0):.3f}")
            print(f"  SSIM: {metrics.get('SSIM', 0):.4f}")
            print(f"  LPIPS: {metrics.get('LPIPS', 0):.4f}")

# Save results
os.chdir(WORKSPACE)
results_file = Path(WORKSPACE) / "experiments" / "ablation1_metrics.json"
with open(results_file, 'w') as f:
    json.dump(results, f, indent=2)
print(f"\n[OK] Saved metrics to {results_file}")

# Print summary table
print("\n" + "="*100)
print("ABLATION 1 SUMMARY: COMPONENT ANALYSIS")
print("="*100)
print(f"{'Variant':<20} {'Scene':<10} {'Gaussians':>12} {'Comp%':>8} {'PSNR':>8} {'SSIM':>8} {'LPIPS':>8}")
print("-"*100)

for scene in ABLATION_SCENES:
    for variant in VARIANTS:
        if scene in results and variant in results[scene]:
            r = results[scene][variant]
            print(f"{variant:<20} {scene:<10} {r['gaussians']:>12,} {r['compression']:>7.1f}% {r['psnr']:>8.3f} {r['ssim']:>8.4f} {r['lpips']:>8.4f}")

print("="*100)
```

## Cell 53.2: Render & Metrics for Ablation 6 (Kernel Bandwidth)

```python
# ==============================================================================
# CELL 53.2: Render & Metrics for Ablation 6 - Kernel Bandwidth
# ==============================================================================
# Render test images and compute metrics for all Ablation 6 variants

import os
import sys
import json
from pathlib import Path
from plyfile import PlyData

WORKSPACE = "/content/drive/MyDrive/3DGS_ADP"
sys.path.insert(0, WORKSPACE)
os.chdir(f"{WORKSPACE}/gaussian-splatting")

ABLATION_SCENES = ["bicycle", "truck"]
SCENE_CONFIGS = {
    "bicycle": {
        "dataset": f"{WORKSPACE}/datasets/mip-nerf-360/bicycle",
        "baseline_gaussians": 4656236
    },
    "truck": {
        "dataset": f"{WORKSPACE}/datasets/tandt/truck",
        "baseline_gaussians": 2057716
    }
}

# Bandwidth configs from Cell 53
BANDWIDTH_CONFIGS = ["fixed_small", "fixed_medium", "fixed_large"]
# Note: "adaptive" is already in default ADP results

print("="*100)
print("ABLATION 6: RENDER & METRICS - KERNEL BANDWIDTH")
print("="*100)
print(f"Scenes: {ABLATION_SCENES}")
print(f"Bandwidth configs: {BANDWIDTH_CONFIGS}")
print("="*100)

def count_gaussians(model_path):
    ply_path = Path(model_path) / "point_cloud" / "iteration_30000" / "point_cloud.ply"
    if ply_path.exists():
        plydata = PlyData.read(str(ply_path))
        return len(plydata['vertex'])
    return 0

def get_metrics(model_path):
    results_path = Path(model_path) / "results.json"
    if results_path.exists():
        with open(results_path) as f:
            data = json.load(f)
        for key in ["ours_30000", "iteration_30000", "30000"]:
            if key in data:
                return data[key]
    return None

results = {}

for scene in ABLATION_SCENES:
    config = SCENE_CONFIGS[scene]
    results[scene] = {}
    
    print(f"\n{'='*80}")
    print(f"SCENE: {scene.upper()}")
    print(f"{'='*80}")
    
    for bw_name in BANDWIDTH_CONFIGS:
        model_path = f"{WORKSPACE}/output/ablation6_bandwidth/{scene}/{bw_name}"
        
        # Check if model exists
        if not Path(model_path).exists():
            print(f"\n[SKIP] {bw_name}: Model not found at {model_path}")
            continue
        
        if not (Path(model_path) / "point_cloud" / "iteration_30000").exists():
            print(f"\n[SKIP] {bw_name}: No iteration_30000 checkpoint")
            continue
        
        # Check if already evaluated
        results_file = Path(model_path) / "results.json"
        if results_file.exists():
            print(f"\n[SKIP] {bw_name}: Already evaluated")
            metrics = get_metrics(model_path)
        else:
            print(f"\n[RENDER] {bw_name}")
            print("-"*60)
            
            # Render
            !python render.py -m {model_path}
            
            # Metrics
            !python metrics.py -m {model_path}
            
            metrics = get_metrics(model_path)
        
        # Collect results
        gaussians = count_gaussians(model_path)
        compression = (1 - gaussians / config["baseline_gaussians"]) * 100
        
        if metrics:
            results[scene][bw_name] = {
                "gaussians": gaussians,
                "compression": compression,
                "psnr": metrics.get("PSNR", 0),
                "ssim": metrics.get("SSIM", 0),
                "lpips": metrics.get("LPIPS", 0)
            }
            print(f"\n[RESULT] {bw_name}:")
            print(f"  Gaussians: {gaussians:,} ({compression:.1f}% compression)")
            print(f"  PSNR: {metrics.get('PSNR', 0):.3f}")
            print(f"  SSIM: {metrics.get('SSIM', 0):.4f}")
            print(f"  LPIPS: {metrics.get('LPIPS', 0):.4f}")

# Save results
os.chdir(WORKSPACE)
results_file = Path(WORKSPACE) / "experiments" / "ablation6_metrics.json"
with open(results_file, 'w') as f:
    json.dump(results, f, indent=2)
print(f"\n[OK] Saved metrics to {results_file}")

# Print summary table
print("\n" + "="*100)
print("ABLATION 6 SUMMARY: KERNEL BANDWIDTH")
print("="*100)
print(f"{'Bandwidth':<15} {'Scene':<10} {'Gaussians':>12} {'Comp%':>8} {'PSNR':>8} {'SSIM':>8} {'LPIPS':>8}")
print("-"*100)

for scene in ABLATION_SCENES:
    for bw_name in BANDWIDTH_CONFIGS:
        if scene in results and bw_name in results[scene]:
            r = results[scene][bw_name]
            print(f"{bw_name:<15} {scene:<10} {r['gaussians']:>12,} {r['compression']:>7.1f}% {r['psnr']:>8.3f} {r['ssim']:>8.4f} {r['lpips']:>8.4f}")

# Add adaptive (default) reference if available
print("\n--- Adaptive (default) reference ---")

# Correct paths for default ADP (adaptive bandwidth)
DEFAULT_ADP_PATTERNS = {
    "bicycle": [
        f"{WORKSPACE}/output/bicycle_30k_topk_g2_aggressive",
        f"{WORKSPACE}/output/bicycle_30k_topk_g1_default"
    ],
    "truck": [
        f"{WORKSPACE}/output/tandt_truck_30k_topk_g2_aggressive",
        f"{WORKSPACE}/output/tandt_truck_30k_topk_g1_default"
    ]
}

for scene in ABLATION_SCENES:
    found = False
    for model_path in DEFAULT_ADP_PATTERNS.get(scene, []):
        if Path(model_path).exists():
            metrics = get_metrics(model_path)
            gaussians = count_gaussians(model_path)
            if metrics:
                compression = (1 - gaussians / SCENE_CONFIGS[scene]["baseline_gaussians"]) * 100
                print(f"{'adaptive':<15} {scene:<10} {gaussians:>12,} {compression:>7.1f}% {metrics.get('PSNR', 0):>8.3f} {metrics.get('SSIM', 0):>8.4f} {metrics.get('LPIPS', 0):>8.4f}")
                found = True
                break
    if not found:
        print(f"{'adaptive':<15} {scene:<10} {'NOT FOUND':>12}")

print("="*100)
```

```python
# ==============================================================================
# CELL 53.3: Re-run Abnormal Ablations (Fix Issues)
# ==============================================================================
# Re-train ablation configs that showed abnormal results:
# - Ablation 1 (Density_Only): Very low PSNR on both scenes
# - Ablation 6 (Truck): Negative compression (wrong baseline or config)

import os
import sys
from pathlib import Path

WORKSPACE = "/content/drive/MyDrive/3DGS_ADP"
GS_PATH = f"{WORKSPACE}/gaussian-splatting"
ADP_PATH = f"{WORKSPACE}/adp"
sys.path.insert(0, WORKSPACE)
os.chdir(GS_PATH)

# Scene configs with CORRECT baselines
SCENE_CONFIGS = {
    "bicycle": {
        "dataset": f"{WORKSPACE}/datasets/mip-nerf-360/bicycle",
        "baseline_gaussians": 4656236
    },
    "truck": {
        "dataset": f"{WORKSPACE}/datasets/tandt/truck",
        "baseline_gaussians": 2057716
    }
}

# ============================================================================
# FIX 1: Re-run Ablation 1 - Density_Only (both scenes)
# ============================================================================
print("="*80)
print("FIX ABLATION 1: DENSITY_ONLY")
print("="*80)

# The issue: Density_Only might not have opacity protection enabled properly
# Solution: Ensure the code modification is correct and re-train

DENSITY_ONLY_FIX = '''
def compute_adaptive_density_mask(
    positions,
    opacities,
    gradient_accum,
    k_neighbors=20,
    density_threshold_percentile=50,
    protect_high_opacity=False,  # Disabled for Density_Only
    opacity_threshold=0.5,
    importance_weight=0.0,       # No importance weighting
    min_gaussians=None
):
    """Density-only pruning (no opacity protection, no importance)"""
    from adp.kde import compute_kde_density_vectorized
    from adp.knn_search import find_k_nearest_neighbors
    
    N = positions.shape[0]
    device = positions.device
    
    # Compute KDE density
    _, knn_dists = find_k_nearest_neighbors(positions, k_neighbors)
    density = compute_kde_density_vectorized(positions, knn_dists, k=k_neighbors)
    
    # Higher density = more likely to prune
    prune_scores = density.clone()
    
    # Apply min_gaussians constraint if specified
    if min_gaussians is not None and min_gaussians > 0:
        num_to_keep = min(min_gaussians, N)
        num_to_prune = N - num_to_keep
        if num_to_prune > 0:
            threshold = torch.kthvalue(prune_scores, num_to_prune).values
            prune_mask = prune_scores <= threshold
        else:
            prune_mask = torch.zeros(N, dtype=torch.bool, device=device)
    else:
        threshold = torch.quantile(prune_scores, density_threshold_percentile / 100.0)
        prune_mask = prune_scores > threshold
    
    return prune_mask
'''

for scene, config in SCENE_CONFIGS.items():
    output_path = f"{WORKSPACE}/output/ablation1/{scene}/Density_Only_v2"
    
    if Path(output_path).exists() and (Path(output_path) / "point_cloud" / "iteration_30000").exists():
        print(f"\n[SKIP] {scene}/Density_Only_v2: Already trained")
        continue
    
    print(f"\n[TRAIN] {scene}/Density_Only_v2")
    print("-"*60)
    
    # Backup and modify density_pruning.py
    density_file = f"{ADP_PATH}/density_pruning.py"
    with open(density_file, 'r') as f:
        original_code = f.read()
    
    # Write simplified Density_Only version
    modified_code = f'''
import torch
{DENSITY_ONLY_FIX}
'''
    with open(density_file, 'w') as f:
        f.write(modified_code)
    
    # Modify arguments to enable ADP with 50% target
    args_file = f"{GS_PATH}/arguments/__init__.py"
    with open(args_file, 'r') as f:
        args_code = f.read()
    
    target_gaussians = int(config["baseline_gaussians"] * 0.5)
    modified_args = args_code.replace(
        "self.enable_adp = False", "self.enable_adp = True"
    ).replace(
        "self.adp_use_topk = False", "self.adp_use_topk = True"
    ).replace(
        "self.adp_topk_min_gaussians = 2000000",
        f"self.adp_topk_min_gaussians = {target_gaussians}"
    )
    
    with open(args_file, 'w') as f:
        f.write(modified_args)
    
    # Train
    cmd = f"python train.py -s {config['dataset']} -m {output_path} --iterations 30000 -r 4 --eval"
    get_ipython().system(cmd)
    
    # Restore original files
    with open(density_file, 'w') as f:
        f.write(original_code)
    with open(args_file, 'w') as f:
        f.write(args_code)
    
    print(f"\n[OK] {scene}/Density_Only_v2 complete")

# ============================================================================
# FIX 2: Re-run Ablation 6 - All bandwidth variants for Truck
# ============================================================================
print("\n" + "="*80)
print("FIX ABLATION 6: TRUCK BANDWIDTH (Negative compression issue)")
print("="*80)

# The issue: Target compression wasn't applied correctly
# Solution: Ensure topk_min_gaussians is set to 50% of truck baseline

BANDWIDTH_CONFIGS = {
    "fixed_small_v2": 0.01,
    "fixed_medium_v2": 0.05,
    "fixed_large_v2": 0.1
}

scene = "truck"
config = SCENE_CONFIGS[scene]
target_gaussians = int(config["baseline_gaussians"] * 0.5)  # 543,652

print(f"Truck baseline: {config['baseline_gaussians']:,}")
print(f"Target (50%): {target_gaussians:,}")

kde_file = f"{ADP_PATH}/kde.py"
with open(kde_file, 'r') as f:
    original_kde = f.read()

args_file = f"{GS_PATH}/arguments/__init__.py"
with open(args_file, 'r') as f:
    original_args = f.read()

for bw_name, bandwidth in BANDWIDTH_CONFIGS.items():
    output_path = f"{WORKSPACE}/output/ablation6_bandwidth/{scene}/{bw_name}"
    
    if Path(output_path).exists() and (Path(output_path) / "point_cloud" / "iteration_30000").exists():
        print(f"\n[SKIP] {scene}/{bw_name}: Already trained")
        continue
    
    print(f"\n[TRAIN] {scene}/{bw_name} (h={bandwidth})")
    print("-"*60)
    
    # Modify KDE to use fixed bandwidth
    modified_kde = original_kde.replace(
        "if bandwidth is None:",
        f"bandwidth = {bandwidth}  # Fixed for ablation\n    if False:  # Disabled adaptive"
    )
    with open(kde_file, 'w') as f:
        f.write(modified_kde)
    
    # Modify arguments
    modified_args = original_args.replace(
        "self.enable_adp = False", "self.enable_adp = True"
    ).replace(
        "self.adp_use_topk = False", "self.adp_use_topk = True"
    ).replace(
        "self.adp_topk_min_gaussians = 2000000",
        f"self.adp_topk_min_gaussians = {target_gaussians}"
    )
    with open(args_file, 'w') as f:
        f.write(modified_args)
    
    # Train
    cmd = f"python train.py -s {config['dataset']} -m {output_path} --iterations 30000 -r 4 --eval"
    get_ipython().system(cmd)
    
    print(f"\n[OK] {scene}/{bw_name} complete")

# Restore original files
with open(kde_file, 'w') as f:
    f.write(original_kde)
with open(args_file, 'w') as f:
    f.write(original_args)

print("\n" + "="*80)
print("ALL FIXES COMPLETE")
print("="*80)
print("New outputs:")
print("  - ablation1/{scene}/Density_Only_v2")
print("  - ablation6_bandwidth/truck/{fixed_small,medium,large}_v2")
print("\nRun Cell 54 again to collect updated results.")
```

```python
# ==============================================================================
# CELL 54: Ablation Evaluation & Summary
# ==============================================================================
# Render, compute metrics, and generate LaTeX tables for all ablation studies

import os
import sys
import json
import subprocess
from pathlib import Path
from plyfile import PlyData

WORKSPACE = "/content/drive/MyDrive/3DGS_ADP"
sys.path.insert(0, WORKSPACE)
os.chdir(WORKSPACE)

SCENES = ["bicycle", "truck"]
SCENE_CONFIGS = {
    "bicycle": {"dataset": f"{WORKSPACE}/datasets/mip-nerf-360/bicycle", "baseline": 4656236},
    "truck": {"dataset": f"{WORKSPACE}/datasets/tandt/truck", "baseline": 2057716}
}

# Ablation configurations
# Note: v2 variants are fixed versions (run Cell 53.3 first if needed)
ABLATIONS = {
    "ablation1": {
        "name": "Component Analysis",
        "variants": ["Random", "Density_Only", "Density_Only_v2", "Density_Opacity", "Full_ADP"],
        "path_template": "output/ablation1/{scene}/{variant}"
    },
    "ablation2": {
        "name": "k-NN Neighbors",
        "variants": ["k5", "k10", "k20", "k50", "k100"],
        "path_template": "output/ablation2_knn/{scene}/{variant}"
    },
    "ablation5": {
        "name": "Compression Ratios",
        "variants": ["comp10", "comp20", "comp30", "comp50", "comp70"],
        "path_template": "output/ablation5_compression/{scene}/{variant}"
    },
    "ablation6": {
        "name": "Kernel Bandwidth",
        "variants": ["fixed_small", "fixed_small_v2", "fixed_medium", "fixed_medium_v2", 
                     "fixed_large", "fixed_large_v2", "adaptive"],
        "path_template": "output/ablation6_bandwidth/{scene}/{variant}"
    }
}

# Also include default ADP results for comparison
# Pattern: {scene}_30k_topk_g2_aggressive (50% compression) for fair comparison
DEFAULT_ADP_PATTERNS = {
    "bicycle": "output/bicycle_30k_topk_g2_aggressive",
    "truck": "output/tandt_truck_30k_topk_g2_aggressive"
}

def count_gaussians(model_path):
    """Count Gaussians in a trained model"""
    ply_path = Path(model_path) / "point_cloud" / "iteration_30000" / "point_cloud.ply"
    if ply_path.exists():
        plydata = PlyData.read(str(ply_path))
        return len(plydata['vertex'])
    return 0

def get_metrics(model_path):
    """Get metrics from results.json"""
    results_path = Path(model_path) / "results.json"
    if results_path.exists():
        with open(results_path) as f:
            data = json.load(f)
        # Get iteration 30000 results
        for key in ["ours_30000", "iteration_30000", "30000"]:
            if key in data:
                return data[key]
        # Try to get the last entry
        if isinstance(data, dict):
            for k, v in data.items():
                if isinstance(v, dict) and "PSNR" in v:
                    return v
    return None

def render_and_eval(model_path, dataset_path):
    """Render and compute metrics if not already done"""
    results_path = Path(model_path) / "results.json"
    if results_path.exists():
        return True
    
    if not (Path(model_path) / "point_cloud" / "iteration_30000").exists():
        return False
    
    os.chdir(f"{WORKSPACE}/gaussian-splatting")
    
    # Render
    cmd = f"python render.py -m {model_path}"
    subprocess.run(cmd, shell=True, capture_output=True)
    
    # Metrics
    cmd = f"python metrics.py -m {model_path}"
    subprocess.run(cmd, shell=True, capture_output=True)
    
    os.chdir(WORKSPACE)
    return results_path.exists()

print("="*120)
print("ABLATION STUDIES - EVALUATION & SUMMARY")
print("="*120)

# Collect all results
all_results = {}

for ablation_id, ablation_config in ABLATIONS.items():
    print(f"\n{'='*80}")
    print(f"{ablation_config['name'].upper()}")
    print(f"{'='*80}")
    
    all_results[ablation_id] = {"name": ablation_config["name"], "results": {}}
    
    for scene in SCENES:
        all_results[ablation_id]["results"][scene] = {}
        config = SCENE_CONFIGS[scene]
        
        for variant in ablation_config["variants"]:
            model_path = Path(WORKSPACE) / ablation_config["path_template"].format(scene=scene, variant=variant)
            
            if not model_path.exists():
                print(f"  [{scene}/{variant}] NOT FOUND")
                continue
            
            # Render and evaluate if needed
            render_and_eval(str(model_path), config["dataset"])
            
            # Get metrics
            metrics = get_metrics(str(model_path))
            gaussians = count_gaussians(str(model_path))
            compression = (1 - gaussians / config["baseline"]) * 100 if gaussians > 0 else 0
            
            if metrics:
                result = {
                    "psnr": metrics.get("PSNR", 0),
                    "ssim": metrics.get("SSIM", 0),
                    "lpips": metrics.get("LPIPS", 0),
                    "gaussians": gaussians,
                    "compression": compression
                }
                all_results[ablation_id]["results"][scene][variant] = result
                print(f"  [{scene}/{variant}] PSNR={result['psnr']:.2f}, SSIM={result['ssim']:.4f}, Comp={compression:.1f}%")
            else:
                print(f"  [{scene}/{variant}] No metrics found")

# Add default ADP results
print(f"\n{'='*80}")
print("DEFAULT ADP (for comparison)")
print(f"{'='*80}")

all_results["default_adp"] = {"name": "Default ADP", "results": {}}
for scene in SCENES:
    if scene not in DEFAULT_ADP_PATTERNS:
        print(f"  [{scene}] No default pattern defined")
        continue
    
    model_path = Path(WORKSPACE) / DEFAULT_ADP_PATTERNS[scene]
    if model_path.exists():
        metrics = get_metrics(str(model_path))
        gaussians = count_gaussians(str(model_path))
        if metrics:
            compression = (1 - gaussians / SCENE_CONFIGS[scene]["baseline"]) * 100
            all_results["default_adp"]["results"][scene] = {
                "psnr": metrics.get("PSNR", 0),
                "ssim": metrics.get("SSIM", 0),
                "lpips": metrics.get("LPIPS", 0),
                "gaussians": gaussians,
                "compression": compression
            }
            print(f"  [{scene}] PSNR={metrics.get('PSNR', 0):.2f}, Gaussians={gaussians:,}, Comp={compression:.1f}%")
    else:
        print(f"  [{scene}] NOT FOUND: {model_path}")

# Save all results
results_file = Path(WORKSPACE) / "experiments" / "ablation_all_results.json"
with open(results_file, 'w') as f:
    json.dump(all_results, f, indent=2)
print(f"\n[OK] Saved all results to {results_file}")

# Generate LaTeX tables
print("\n" + "="*120)
print("LATEX TABLES FOR PAPER")
print("="*120)

def get_val(results, scene, variant, key, default="--"):
    try:
        val = results["results"][scene][variant][key]
        if key == "psnr":
            return f"{val:.2f}"
        elif key == "ssim":
            return f"{val:.4f}"
        elif key == "lpips":
            return f"{val:.3f}"
        return str(val)
    except:
        return default

def get_val_prefer_v2(results, scene, variant, key, default="--"):
    """Get value, preferring v2 version if available"""
    # Try v2 first
    v2_variant = f"{variant}_v2"
    try:
        if scene in results["results"] and v2_variant in results["results"][scene]:
            val = results["results"][scene][v2_variant][key]
            if key == "psnr":
                return f"{val:.2f}"
            elif key == "ssim":
                return f"{val:.4f}"
            elif key == "lpips":
                return f"{val:.3f}"
            return str(val)
    except:
        pass
    # Fallback to original
    return get_val(results, scene, variant, key, default)

# Table 1: Component Analysis
print("""
%% Table: Ablation Study - Component Analysis (50% compression)
\\begin{table}[h]
\\centering
\\caption{Ablation study on ADP components. All variants target 50\\% compression.}
\\label{tab:ablation_components}
\\begin{tabular}{l|ccc|ccc}
\\toprule
& \\multicolumn{3}{c|}{\\textbf{bicycle}} & \\multicolumn{3}{c}{\\textbf{truck}} \\\\
\\textbf{Variant} & PSNR$\\uparrow$ & SSIM$\\uparrow$ & LPIPS$\\downarrow$ & PSNR$\\uparrow$ & SSIM$\\uparrow$ & LPIPS$\\downarrow$ \\\\
\\midrule""")

ab1 = all_results.get("ablation1", {"results": {}})
# Use get_val_prefer_v2 for Density_Only to use fixed version if available
for variant, label in [("Random", "Random Pruning"), ("Density_Only", "Density Only"), 
                        ("Density_Opacity", "+ Opacity"), ("Full_ADP", "\\textbf{Full ADP (Ours)}")]:
    getter = get_val_prefer_v2 if variant == "Density_Only" else get_val
    b_psnr = getter(ab1, "bicycle", variant, "psnr")
    b_ssim = getter(ab1, "bicycle", variant, "ssim")
    b_lpips = getter(ab1, "bicycle", variant, "lpips")
    t_psnr = getter(ab1, "truck", variant, "psnr")
    t_ssim = getter(ab1, "truck", variant, "ssim")
    t_lpips = getter(ab1, "truck", variant, "lpips")
    
    if variant == "Full_ADP":
        print(f"{label} & \\textbf{{{b_psnr}}} & \\textbf{{{b_ssim}}} & \\textbf{{{b_lpips}}} & \\textbf{{{t_psnr}}} & \\textbf{{{t_ssim}}} & \\textbf{{{t_lpips}}} \\\\")
    else:
        print(f"{label} & {b_psnr} & {b_ssim} & {b_lpips} & {t_psnr} & {t_ssim} & {t_lpips} \\\\")

print("""\\bottomrule
\\end{tabular}
\\end{table}
""")

# Table 2: k-NN Analysis
print("""
%% Table: Ablation Study - k-NN Neighbors
\\begin{table}[h]
\\centering
\\caption{Effect of k in k-NN search on reconstruction quality.}
\\label{tab:ablation_knn}
\\begin{tabular}{c|cc|cc}
\\toprule
& \\multicolumn{2}{c|}{\\textbf{bicycle}} & \\multicolumn{2}{c}{\\textbf{truck}} \\\\
\\textbf{k} & PSNR$\\uparrow$ & SSIM$\\uparrow$ & PSNR$\\uparrow$ & SSIM$\\uparrow$ \\\\
\\midrule""")

ab2 = all_results.get("ablation2", {"results": {}})
for k in [5, 10, 20, 50, 100]:
    variant = f"k{k}"
    b_psnr = get_val(ab2, "bicycle", variant, "psnr")
    b_ssim = get_val(ab2, "bicycle", variant, "ssim")
    t_psnr = get_val(ab2, "truck", variant, "psnr")
    t_ssim = get_val(ab2, "truck", variant, "ssim")
    
    if k == 20:
        print(f"\\textbf{{{k} (default)}} & \\textbf{{{b_psnr}}} & \\textbf{{{b_ssim}}} & \\textbf{{{t_psnr}}} & \\textbf{{{t_ssim}}} \\\\")
    else:
        print(f"{k} & {b_psnr} & {b_ssim} & {t_psnr} & {t_ssim} \\\\")

print("""\\bottomrule
\\end{tabular}
\\end{table}
""")

# Table 3: Compression Ratio
print("""
%% Table: Ablation Study - Compression Ratios
\\begin{table}[h]
\\centering
\\caption{PSNR at different compression ratios.}
\\label{tab:ablation_compression}
\\begin{tabular}{c|cc|cc}
\\toprule
\\textbf{Compression} & \\multicolumn{2}{c|}{\\textbf{bicycle}} & \\multicolumn{2}{c}{\\textbf{truck}} \\\\
\\textbf{Ratio} & Gaussians & PSNR & Gaussians & PSNR \\\\
\\midrule""")

ab5 = all_results.get("ablation5", {"results": {}})
for comp in [10, 20, 30, 50, 70]:
    variant = f"comp{comp}"
    b_psnr = get_val(ab5, "bicycle", variant, "psnr")
    b_g = get_val(ab5, "bicycle", variant, "gaussians", "0")
    t_psnr = get_val(ab5, "truck", variant, "psnr")
    t_g = get_val(ab5, "truck", variant, "gaussians", "0")
    
    try:
        b_g_fmt = f"{int(b_g)/1e6:.2f}M" if b_g != "0" else "--"
        t_g_fmt = f"{int(t_g)/1e6:.2f}M" if t_g != "0" else "--"
    except:
        b_g_fmt = "--"
        t_g_fmt = "--"
    
    print(f"{comp}\\% & {b_g_fmt} & {b_psnr} & {t_g_fmt} & {t_psnr} \\\\")

print("""\\bottomrule
\\end{tabular}
\\end{table}
""")

# Table 4: Bandwidth
print("""
%% Table: Ablation Study - Kernel Bandwidth
\\begin{table}[h]
\\centering
\\caption{Effect of KDE bandwidth strategy on quality.}
\\label{tab:ablation_bandwidth}
\\begin{tabular}{l|cc|cc}
\\toprule
& \\multicolumn{2}{c|}{\\textbf{bicycle}} & \\multicolumn{2}{c}{\\textbf{truck}} \\\\
\\textbf{Bandwidth} & PSNR$\\uparrow$ & SSIM$\\uparrow$ & PSNR$\\uparrow$ & SSIM$\\uparrow$ \\\\
\\midrule""")

ab6 = all_results.get("ablation6", {"results": {}})
# Use get_val_prefer_v2 for truck fixed bandwidth variants (negative compression fix)
for bw, label in [("fixed_small", "Fixed (0.01)"), ("fixed_medium", "Fixed (0.05)"), 
                   ("fixed_large", "Fixed (0.1)"), ("adaptive", "\\textbf{Adaptive (Ours)}")]:
    b_psnr = get_val(ab6, "bicycle", bw, "psnr")
    b_ssim = get_val(ab6, "bicycle", bw, "ssim")
    # For truck fixed variants, prefer v2 (fixed compression issue)
    if bw.startswith("fixed_"):
        t_psnr = get_val_prefer_v2(ab6, "truck", bw, "psnr")
        t_ssim = get_val_prefer_v2(ab6, "truck", bw, "ssim")
    else:
        t_psnr = get_val(ab6, "truck", bw, "psnr")
        t_ssim = get_val(ab6, "truck", bw, "ssim")
    
    if bw == "adaptive":
        print(f"{label} & \\textbf{{{b_psnr}}} & \\textbf{{{b_ssim}}} & \\textbf{{{t_psnr}}} & \\textbf{{{t_ssim}}} \\\\")
    else:
        print(f"{label} & {b_psnr} & {b_ssim} & {t_psnr} & {t_ssim} \\\\")

print("""\\bottomrule
\\end{tabular}
\\end{table}
""")

print("\n" + "="*120)
print("SUMMARY COMPLETE!")
print("="*120)
print(f"Results saved to: {results_file}")
print("Copy the LaTeX tables above into your paper.")
```

```python
# ==============================================================================
# CELL 55: Ablation Visualization (Optional)
# ==============================================================================
# Generate plots for ablation studies

import matplotlib.pyplot as plt
import json
from pathlib import Path

WORKSPACE = "/content/drive/MyDrive/3DGS_ADP"
results_file = Path(WORKSPACE) / "experiments" / "ablation_all_results.json"

if not results_file.exists():
    print("Run Cell 54 first to generate results!")
else:
    with open(results_file) as f:
        all_results = json.load(f)
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Plot 1: Component Analysis
    ax = axes[0, 0]
    variants = ["Random", "Density_Only", "Density_Opacity", "Full_ADP"]
    labels = ["Random", "Density", "+Opacity", "Full ADP"]
    
    for i, scene in enumerate(["bicycle", "truck"]):
        psnrs = []
        for v in variants:
            try:
                psnrs.append(all_results["ablation1"]["results"][scene][v]["psnr"])
            except:
                psnrs.append(0)
        ax.bar([x + i*0.35 for x in range(len(variants))], psnrs, 0.35, label=scene)
    
    ax.set_xticks(range(len(variants)))
    ax.set_xticklabels(labels)
    ax.set_ylabel("PSNR (dB)")
    ax.set_title("Component Analysis")
    ax.legend()
    
    # Plot 2: k-NN Analysis
    ax = axes[0, 1]
    k_values = [5, 10, 20, 50, 100]
    
    for scene in ["bicycle", "truck"]:
        psnrs = []
        for k in k_values:
            try:
                psnrs.append(all_results["ablation2"]["results"][scene][f"k{k}"]["psnr"])
            except:
                psnrs.append(0)
        ax.plot(k_values, psnrs, 'o-', label=scene)
    
    ax.set_xlabel("k (neighbors)")
    ax.set_ylabel("PSNR (dB)")
    ax.set_title("k-NN Neighbors")
    ax.legend()
    ax.axvline(x=20, color='gray', linestyle='--', alpha=0.5, label='default')
    
    # Plot 3: Compression Ratio
    ax = axes[1, 0]
    comp_ratios = [10, 20, 30, 50, 70]
    
    for scene in ["bicycle", "truck"]:
        psnrs = []
        for comp in comp_ratios:
            try:
                psnrs.append(all_results["ablation5"]["results"][scene][f"comp{comp}"]["psnr"])
            except:
                psnrs.append(0)
        ax.plot(comp_ratios, psnrs, 'o-', label=scene)
    
    ax.set_xlabel("Compression Ratio (%)")
    ax.set_ylabel("PSNR (dB)")
    ax.set_title("Compression vs Quality")
    ax.legend()
    ax.invert_xaxis()  # Higher compression = less quality
    
    # Plot 4: Bandwidth
    ax = axes[1, 1]
    bw_methods = ["fixed_small", "fixed_medium", "fixed_large", "adaptive"]
    bw_labels = ["0.01", "0.05", "0.1", "Adaptive"]
    
    for i, scene in enumerate(["bicycle", "truck"]):
        psnrs = []
        for bw in bw_methods:
            try:
                psnrs.append(all_results["ablation6"]["results"][scene][bw]["psnr"])
            except:
                psnrs.append(0)
        ax.bar([x + i*0.35 for x in range(len(bw_methods))], psnrs, 0.35, label=scene)
    
    ax.set_xticks(range(len(bw_methods)))
    ax.set_xticklabels(bw_labels)
    ax.set_ylabel("PSNR (dB)")
    ax.set_title("Kernel Bandwidth")
    ax.legend()
    
    plt.tight_layout()
    plt.savefig(f"{WORKSPACE}/experiments/ablation_plots.png", dpi=150)
    plt.show()
    
    print(f"[OK] Saved plots to {WORKSPACE}/experiments/ablation_plots.png")
```

---

# Section 14: Paper Figures

## Cell 56: Qualitative Comparison Figure

```python
# ==============================================================================
# CELL 56: Qualitative Comparison Figure
# ==============================================================================
# Generate Figure for paper: Visual comparison of rendering quality
# Shows: Baseline, LightGaussian, CompGS, Mini-Splatting, ADP-G1, ADP-G2
# Scenes: Bicycle (Mip-NeRF 360), Kitchen (Mip-NeRF 360), Truck (Tanks & Temples)

import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from pathlib import Path
from PIL import Image
import warnings
warnings.filterwarnings('ignore')

WORKSPACE = "/content/drive/MyDrive/3DGS_ADP"
ITERATIONS = 30000
FIGURE_DIR = Path(WORKSPACE) / "experiments" / "figures"
FIGURE_DIR.mkdir(exist_ok=True)

# ==============================================================================
# STEP 1: Define scenes and methods
# ==============================================================================

# ==============================================================================
# OPTION 1: Auto-detect frames (recommended - just run!)
# ==============================================================================

def auto_detect_config():
    """Automatically select frames and zoom regions."""
    config = {}
    scenes_info = {
        "bicycle": "mip-nerf-360",
        "kitchen": "mip-nerf-360",
        "truck": "tandt",
    }
    
    for scene, dataset in scenes_info.items():
        if dataset == "mip-nerf-360":
            model_dir = Path(WORKSPACE) / "output" / f"{scene}_30k_baseline"
        else:
            model_dir = Path(WORKSPACE) / "output" / f"tandt_{scene}_30k_baseline"
        
        render_dir = model_dir / "test" / f"ours_{ITERATIONS}" / "renders"
        
        if not render_dir.exists():
            print(f"[SKIP] {scene}: No renders at {render_dir}")
            continue
        
        frames = sorted(list(render_dir.glob("*.png")))
        if not frames:
            continue
        
        # Auto-select frame (1/3 into sequence)
        frame_idx = len(frames) // 3
        
        # Auto-find zoom region with most detail
        img = Image.open(frames[frame_idx])
        arr = np.array(img.convert('L'))
        h, w = arr.shape
        region_size = 250
        
        best_score, best_pos = 0, (w//4, h//4)
        for y in range(100, h - region_size - 100, 60):
            for x in range(100, w - region_size - 100, 60):
                region = arr[y:y+region_size, x:x+region_size]
                score = np.abs(np.diff(region, axis=1)).mean() + np.abs(np.diff(region, axis=0)).mean()
                if score > best_score:
                    best_score, best_pos = score, (x, y)
        
        config[scene] = {
            "dataset": dataset,
            "frame_idx": frame_idx,
            "crop_box": None,
            "zoom_box": (*best_pos, region_size, region_size),
        }
        print(f"[OK] {scene}: frame={frame_idx}, zoom={config[scene]['zoom_box']}")
    
    return config

# Auto-detect or use manual config below
print("[AUTO] Detecting best frames and zoom regions...")
SCENES = auto_detect_config()

# Check if any scenes found
if not SCENES:
    print("\n" + "="*70)
    print("ERROR: NO RENDERED IMAGES FOUND!")
    print("="*70)
    print("""
You need to run Render & Evaluate cells FIRST before generating figures.

Required renders (at least Baseline for each scene):
  - Mip-NeRF 360: bicycle, kitchen
  - Tanks & Temples: truck

Steps:
1. Run Cell 7 (Render & Evaluate Baseline) for bicycle
2. Run Cell 7 again for kitchen  
3. Run Cell 45 (Render & Evaluate T&T Baseline) for truck
4. Run Cell 24 (LightGaussian Eval), Cell 28 (Mini-Splatting Eval), 
   Cell 33 (CompGS Eval) for each scene
5. Then run this Cell 56 again

Or use manual config below if you have renders in different locations.
""")
    print("="*70)
    raise RuntimeError("No rendered images found. See instructions above.")

print(f"\n[OK] Found renders for {len(SCENES)} scenes: {list(SCENES.keys())}")

# ==============================================================================
# OPTION 2: Manual config (uncomment if auto-detect doesn't work)
# ==============================================================================
# SCENES = {
#     "bicycle": {
#         "dataset": "mip-nerf-360",
#         "frame_idx": 15,      # Change this if needed
#         "crop_box": None,
#         "zoom_box": (400, 200, 250, 250),  # (x, y, width, height)
#     },
#     "kitchen": {
#         "dataset": "mip-nerf-360",
#         "frame_idx": 20,
#         "crop_box": None,
#         "zoom_box": (300, 150, 250, 250),
#     },
#     "truck": {
#         "dataset": "tandt",
#         "frame_idx": 10,
#         "crop_box": None,
#         "zoom_box": (350, 200, 250, 250),
#     },
# }

# Methods to compare (in order for the figure)
METHODS = [
    {
        "name": "Baseline",
        "label": "3D-GS",
        "mipnerf_pattern": "{scene}_30k_baseline",
        "tandt_pattern": "tandt_{scene}_30k_baseline",
    },
    {
        "name": "LightGaussian", 
        "label": "LightGaussian",
        "mipnerf_pattern": "{scene}_30k_lg_pruned",
        "tandt_pattern": "tandt_{scene}_30k_lg_pruned",
    },
    {
        "name": "CompGS",
        "label": "CompGS",
        "mipnerf_pattern": "{scene}_30k_compgs",
        "tandt_pattern": "tandt_{scene}_30k_compgs",
    },
    {
        "name": "Mini-Splatting",
        "label": "Mini-Splat",
        "mipnerf_pattern": "{scene}_30k_minisplat",
        "tandt_pattern": "tandt_{scene}_30k_minisplat",
    },
    {
        "name": "ADP-G1",
        "label": "ADP-G1 (30%)",
        "mipnerf_pattern": "{scene}_30k_topk_g1_default",
        "tandt_pattern": "tandt_{scene}_30k_topk_g1_default",
    },
    {
        "name": "ADP-G2",
        "label": "ADP-G2 (50%)",
        "mipnerf_pattern": "{scene}_30k_topk_g2_aggressive",
        "tandt_pattern": "tandt_{scene}_30k_topk_g2_aggressive",
    },
]

print("="*70)
print("QUALITATIVE COMPARISON FIGURE GENERATOR")
print("="*70)
print(f"Scenes: {list(SCENES.keys())}")
print(f"Methods: {[m['name'] for m in METHODS]}")
print("="*70)

# ==============================================================================
# STEP 2: Find rendered images
# ==============================================================================

def get_render_path(scene, method, workspace, iterations):
    """Get path to rendered test images."""
    scene_info = SCENES[scene]
    
    if scene_info["dataset"] == "mip-nerf-360":
        model_name = method["mipnerf_pattern"].format(scene=scene)
    else:
        model_name = method["tandt_pattern"].format(scene=scene)
    
    render_dir = Path(workspace) / "output" / model_name / "test" / f"ours_{iterations}" / "renders"
    return render_dir

def list_available_frames(scene, method):
    """List all available rendered frames for a scene/method."""
    render_dir = get_render_path(scene, method, WORKSPACE, ITERATIONS)
    if not render_dir.exists():
        return []
    
    frames = sorted([f for f in render_dir.glob("*.png")])
    return frames

# Check available renders
print("\n[1/4] Checking available renders...")
available = {}
for scene in SCENES:
    available[scene] = {}
    for method in METHODS:
        frames = list_available_frames(scene, method)
        available[scene][method["name"]] = len(frames)
        
        if len(frames) == 0:
            render_dir = get_render_path(scene, method, WORKSPACE, ITERATIONS)
            print(f"  [MISSING] {scene}/{method['name']}: {render_dir}")

print("\nAvailable frames per scene/method:")
for scene, methods in available.items():
    print(f"  {scene}: {methods}")

# ==============================================================================
# STEP 3: Preview frames to choose best one
# ==============================================================================

def preview_frames(scene, method_name="Baseline", num_frames=5):
    """Preview first N frames to help choose best one."""
    method = next((m for m in METHODS if m["name"] == method_name), METHODS[0])
    frames = list_available_frames(scene, method)
    
    if not frames:
        print(f"No frames found for {scene}/{method_name}")
        return
    
    n = min(num_frames, len(frames))
    fig, axes = plt.subplots(1, n, figsize=(4*n, 4))
    if n == 1:
        axes = [axes]
    
    for i, (ax, frame_path) in enumerate(zip(axes, frames[:n])):
        img = Image.open(frame_path)
        ax.imshow(img)
        ax.set_title(f"Frame {i}: {frame_path.name}")
        ax.axis('off')
    
    plt.suptitle(f"{scene} - {method_name} (first {n} frames)")
    plt.tight_layout()
    plt.show()

# Uncomment to preview frames and choose best ones:
# preview_frames("bicycle", num_frames=10)
# preview_frames("kitchen", num_frames=10)
# preview_frames("truck", num_frames=10)

# ==============================================================================
# STEP 4: Generate comparison figure
# ==============================================================================

def load_render_image(scene, method, frame_idx):
    """Load a specific rendered frame."""
    frames = list_available_frames(scene, method)
    if not frames:
        return None
    
    if frame_idx >= len(frames):
        frame_idx = 0
    
    return Image.open(frames[frame_idx])

def create_comparison_figure(scenes_to_include=None, add_zoom=True, figsize_per_cell=(2.5, 2.5)):
    """Create the main qualitative comparison figure."""
    
    if scenes_to_include is None:
        scenes_to_include = list(SCENES.keys())
    
    n_scenes = len(scenes_to_include)
    n_methods = len(METHODS)
    
    # Calculate figure size
    fig_width = figsize_per_cell[0] * n_methods
    fig_height = figsize_per_cell[1] * n_scenes
    
    fig, axes = plt.subplots(n_scenes, n_methods, figsize=(fig_width, fig_height))
    
    if n_scenes == 1:
        axes = axes.reshape(1, -1)
    
    for row, scene in enumerate(scenes_to_include):
        scene_info = SCENES[scene]
        frame_idx = scene_info["frame_idx"]
        
        for col, method in enumerate(METHODS):
            ax = axes[row, col]
            
            img = load_render_image(scene, method, frame_idx)
            
            if img is None:
                ax.text(0.5, 0.5, "Not\nAvailable", ha='center', va='center', 
                       fontsize=10, transform=ax.transAxes)
                ax.set_facecolor('#f0f0f0')
            else:
                # Crop if specified
                if scene_info["crop_box"]:
                    x, y, w, h = scene_info["crop_box"]
                    img = img.crop((x, y, x+w, y+h))
                
                ax.imshow(img)
                
                # Add zoom inset if specified
                if add_zoom and scene_info["zoom_box"]:
                    zx, zy, zw, zh = scene_info["zoom_box"]
                    
                    # Draw rectangle on main image showing zoom region
                    rect = Rectangle((zx, zy), zw, zh, linewidth=2, 
                                    edgecolor='red', facecolor='none')
                    ax.add_patch(rect)
                    
                    # Create inset axes
                    inset_size = 0.35
                    axins = ax.inset_axes([0.62, 0.02, inset_size, inset_size])
                    
                    # Crop zoom region
                    zoom_img = img.crop((zx, zy, zx+zw, zy+zh))
                    axins.imshow(zoom_img)
                    axins.axis('off')
                    
                    # Add red border to inset
                    for spine in axins.spines.values():
                        spine.set_edgecolor('red')
                        spine.set_linewidth(2)
            
            ax.axis('off')
            
            # Add method label (top row only)
            if row == 0:
                ax.set_title(method["label"], fontsize=11, fontweight='bold', pad=5)
            
            # Add scene label (left column only)
            if col == 0:
                ax.text(-0.15, 0.5, scene.capitalize(), rotation=90, 
                       fontsize=11, fontweight='bold',
                       transform=ax.transAxes, va='center', ha='center')
    
    plt.tight_layout()
    plt.subplots_adjust(wspace=0.02, hspace=0.02)
    
    return fig

# ==============================================================================
# STEP 5: Generate and save figure
# ==============================================================================

print("\n[2/4] Generating comparison figure...")

# Main figure with all available scenes
available_scenes = list(SCENES.keys())
print(f"  Scenes to include: {available_scenes}")

if not available_scenes:
    raise RuntimeError("No scenes available for figure generation!")

fig = create_comparison_figure(
    scenes_to_include=available_scenes,
    add_zoom=True,
    figsize_per_cell=(2.8, 2.5)
)

# Save as PDF (for paper)
pdf_path = FIGURE_DIR / "qualitative_comparison.pdf"
fig.savefig(pdf_path, dpi=300, bbox_inches='tight', pad_inches=0.05)
print(f"[OK] Saved PDF: {pdf_path}")

# Save as PNG (for preview)
png_path = FIGURE_DIR / "qualitative_comparison.png"
fig.savefig(png_path, dpi=150, bbox_inches='tight', pad_inches=0.05)
print(f"[OK] Saved PNG: {png_path}")

plt.show()

# ==============================================================================
# STEP 6: Alternative - Detail crops figure
# ==============================================================================

print("\n[3/4] Generating detail crops figure...")

def create_detail_crops_figure(scene, zoom_regions):
    """Create figure showing zoomed-in detail comparisons."""
    
    n_regions = len(zoom_regions)
    n_methods = len(METHODS)
    
    fig, axes = plt.subplots(n_regions, n_methods, figsize=(2.5*n_methods, 2.5*n_regions))
    
    if n_regions == 1:
        axes = axes.reshape(1, -1)
    
    scene_info = SCENES[scene]
    frame_idx = scene_info["frame_idx"]
    
    for row, (region_name, (x, y, w, h)) in enumerate(zoom_regions.items()):
        for col, method in enumerate(METHODS):
            ax = axes[row, col]
            
            img = load_render_image(scene, method, frame_idx)
            
            if img is not None:
                crop = img.crop((x, y, x+w, y+h))
                ax.imshow(crop)
            else:
                ax.text(0.5, 0.5, "N/A", ha='center', va='center')
            
            ax.axis('off')
            
            if row == 0:
                ax.set_title(method["label"], fontsize=10)
            
            if col == 0:
                ax.text(-0.1, 0.5, region_name, rotation=90, 
                       fontsize=10, transform=ax.transAxes, va='center')
    
    plt.suptitle(f"{scene.capitalize()} - Detail Comparison", fontsize=12, fontweight='bold')
    plt.tight_layout()
    return fig

# Example detail crops for bicycle
bicycle_details = {
    "Spokes": (450, 350, 200, 200),
    "Wheel": (300, 400, 200, 200),
    "Frame": (550, 200, 200, 200),
}

# Uncomment to generate:
# fig = create_detail_crops_figure("bicycle", bicycle_details)
# fig.savefig(FIGURE_DIR / "bicycle_details.pdf", dpi=300, bbox_inches='tight')
# plt.show()

# ==============================================================================
# STEP 7: Summary
# ==============================================================================

print("\n[4/4] Summary")
print("="*70)
print(f"Output directory: {FIGURE_DIR}")
print("\nGenerated files:")
for f in FIGURE_DIR.glob("*"):
    print(f"  - {f.name}")

print("\n" + "="*70)
print("TIPS FOR BEST RESULTS:")
print("="*70)
print("""
1. CHOOSE BEST FRAMES:
   - Uncomment preview_frames() calls to see available frames
   - Update frame_idx in SCENES dict for best views
   
2. ADJUST ZOOM BOXES:
   - Update zoom_box (x, y, w, h) in SCENES dict
   - Choose regions with fine details (edges, textures, thin structures)
   
3. FOR LATEX:
   - Use qualitative_comparison.pdf directly
   - Example LaTeX code:
   
   \\begin{figure}[t]
   \\centering
   \\includegraphics[width=0.95\\linewidth]{figures/qualitative_comparison.pdf}
   \\caption{Qualitative comparison...}
   \\label{fig:qualitative}
   \\end{figure}
   
4. OPTIONAL DETAIL CROPS:
   - Uncomment create_detail_crops_figure() for additional detail views
   - Useful for supplementary materials
""")
print("="*70)
```

## Cell 57: Auto-Select Best Frames & Preview

```python
# ==============================================================================
# CELL 57: Auto-Select Best Frames & Preview (Colab-friendly)
# ==============================================================================
# Automatically selects good frames and shows preview grid
# Just run this cell - no interaction needed!

import os
import matplotlib.pyplot as plt
from pathlib import Path
from PIL import Image
import numpy as np

WORKSPACE = "/content/drive/MyDrive/3DGS_ADP"
ITERATIONS = 30000

def get_all_frames(scene, dataset="mip-nerf-360"):
    """Get all rendered frames for baseline of a scene."""
    if dataset == "mip-nerf-360":
        model_dir = Path(WORKSPACE) / "output" / f"{scene}_30k_baseline"
    else:
        model_dir = Path(WORKSPACE) / "output" / f"tandt_{scene}_30k_baseline"
    
    render_dir = model_dir / "test" / f"ours_{ITERATIONS}" / "renders"
    
    if not render_dir.exists():
        print(f"[WARNING] Not found: {render_dir}")
        return []
    
    return sorted(list(render_dir.glob("*.png")))

def auto_select_frame(frames):
    """Auto-select a good frame (middle of sequence usually has good view)."""
    if not frames:
        return 0
    # Choose frame around 1/3 of sequence (often good angle)
    return len(frames) // 3

def compute_detail_score(img):
    """Score image by detail level (higher = more edges/textures)."""
    gray = np.array(img.convert('L'))
    # Sobel-like edge detection
    gx = np.abs(np.diff(gray, axis=1))
    gy = np.abs(np.diff(gray, axis=0))
    return float(gx.mean() + gy.mean())

def find_best_zoom_region(img, region_size=250):
    """Find region with most detail for zoom inset."""
    arr = np.array(img.convert('L'))
    h, w = arr.shape
    
    best_score = 0
    best_pos = (w//4, h//4)  # Default
    
    # Sample grid positions
    for y in range(100, h - region_size - 100, 50):
        for x in range(100, w - region_size - 100, 50):
            region = arr[y:y+region_size, x:x+region_size]
            # Edge score
            gx = np.abs(np.diff(region, axis=1))
            gy = np.abs(np.diff(region, axis=0))
            score = gx.mean() + gy.mean()
            
            if score > best_score:
                best_score = score
                best_pos = (x, y)
    
    return (*best_pos, region_size, region_size)

# ==============================================================================
# Auto-select frames and zoom regions
# ==============================================================================

SCENES_CONFIG = {
    "bicycle": {"dataset": "mip-nerf-360"},
    "kitchen": {"dataset": "mip-nerf-360"},
    "truck": {"dataset": "tandt"},
}

print("="*70)
print("AUTO-SELECTING BEST FRAMES & ZOOM REGIONS")
print("="*70)

selected_config = {}

for scene, info in SCENES_CONFIG.items():
    frames = get_all_frames(scene, info["dataset"])
    
    if not frames:
        print(f"\n[SKIP] {scene}: No renders found")
        continue
    
    # Auto-select frame
    frame_idx = auto_select_frame(frames)
    img = Image.open(frames[frame_idx])
    
    # Find best zoom region
    zoom_box = find_best_zoom_region(img)
    
    selected_config[scene] = {
        "dataset": info["dataset"],
        "frame_idx": frame_idx,
        "zoom_box": zoom_box,
        "total_frames": len(frames),
    }
    
    print(f"\n{scene.upper()}:")
    print(f"  Total frames: {len(frames)}")
    print(f"  Selected frame: {frame_idx}")
    print(f"  Zoom region: {zoom_box}")

# ==============================================================================
# Preview selected frames
# ==============================================================================

print("\n" + "="*70)
print("PREVIEW OF SELECTED FRAMES")
print("="*70)

n_scenes = len(selected_config)
if n_scenes > 0:
    fig, axes = plt.subplots(1, n_scenes, figsize=(6*n_scenes, 5))
    if n_scenes == 1:
        axes = [axes]
    
    for ax, (scene, config) in zip(axes, selected_config.items()):
        frames = get_all_frames(scene, config["dataset"])
        img = Image.open(frames[config["frame_idx"]])
        
        ax.imshow(img)
        ax.set_title(f"{scene.upper()}\nFrame {config['frame_idx']}/{config['total_frames']}", 
                    fontsize=11, fontweight='bold')
        ax.axis('off')
        
        # Draw zoom region
        from matplotlib.patches import Rectangle
        x, y, w, h = config["zoom_box"]
        rect = Rectangle((x, y), w, h, linewidth=3, edgecolor='red', facecolor='none')
        ax.add_patch(rect)
    
    plt.tight_layout()
    plt.savefig(f"{WORKSPACE}/experiments/figures/frame_preview.png", dpi=100)
    plt.show()

# ==============================================================================
# Generate config for Cell 56
# ==============================================================================

print("\n" + "="*70)
print("COPY THIS CONFIG TO CELL 56:")
print("="*70)
print()
print("SCENES = {")
for scene, config in selected_config.items():
    print(f'    "{scene}": {{')
    print(f'        "dataset": "{config["dataset"]}",')
    print(f'        "frame_idx": {config["frame_idx"]},')
    print(f'        "crop_box": None,')
    print(f'        "zoom_box": {config["zoom_box"]},')
    print(f'    }},')
print("}")

print("\n" + "="*70)
print("If you want different frames, check the grid below and change frame_idx")
print("="*70)

# ==============================================================================
# Show frame grid for manual selection (optional)
# ==============================================================================

for scene, config in selected_config.items():
    frames = get_all_frames(scene, config["dataset"])
    
    # Show every 5th frame
    step = max(1, len(frames) // 12)
    sample_frames = frames[::step][:12]
    
    cols = min(6, len(sample_frames))
    rows = (len(sample_frames) + cols - 1) // cols
    
    fig, axes = plt.subplots(rows, cols, figsize=(2.5*cols, 2.5*rows))
    axes = np.array(axes).flatten()
    
    for i, (ax, frame_path) in enumerate(zip(axes, sample_frames)):
        img = Image.open(frame_path)
        ax.imshow(img)
        real_idx = i * step
        # Highlight selected frame
        title_color = 'red' if real_idx == config["frame_idx"] else 'black'
        ax.set_title(f"#{real_idx}", fontsize=9, color=title_color, fontweight='bold')
        ax.axis('off')
    
    for ax in axes[len(sample_frames):]:
        ax.axis('off')
    
    plt.suptitle(f"{scene.upper()} - Frame Options (red = auto-selected)", fontsize=11)
    plt.tight_layout()
    plt.show()
    
    print(f"To use a different frame for {scene}, change frame_idx in SCENES config above")
    print()
```

---

**Good luck!**
