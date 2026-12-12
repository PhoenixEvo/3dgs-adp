# Reproducing ADP

The GTSD 2026 experiments used one run per configuration, seed 42, 30,000 iterations and an NVIDIA L4 with 24 GB memory. GPU kernels, neighbor search and package versions can affect exact counts and scores. Keep fresh runs separate from archived models.

## Environment

Run these examples in Bash from the repository root. Use an isolated Python environment with CUDA-enabled PyTorch, matching torchvision, a compatible CUDA toolkit and C++ compiler. Install PyTorch3D built for that environment for the paper's GPU neighbor search. The implementation also supports FAISS GPU and SciPy neighbor search. The renderer requires CUDA even with SciPy.

```sh
git clone https://github.com/PhoenixEvo/3dgs-adp.git
cd 3dgs-adp
python -m pip install numpy scipy pillow plyfile tqdm opencv-python ninja
python -m pip install --no-build-isolation ./gaussian-splatting/submodules/simple-knn
python -m pip install --no-build-isolation ./gaussian-splatting/submodules/diff-gaussian-rasterization
python -m pip install --no-build-isolation ./gaussian-splatting/submodules/fused-ssim
python -c "import torch; assert torch.cuda.is_available(); from adp.knn_search import get_available_backend; print(get_available_backend())"
python gaussian-splatting/train.py --help
```

The extension sources ship in this checkout. Verify that the backend prints `pytorch3d` before comparing with the paper. TensorBoard is optional. A clean environment without TensorFlow avoids conflicts between TensorBoard and older TensorFlow installations.

For video export only, add FFmpeg with libx264 and ffprobe to PATH. The [visualization pipeline](../visualization/README.md) also supports a CUDA 12 inference path using CuPy. On GPUs with limited memory, run the preview and frame commands separately for each `--methods baseline`, `--methods adp30` and `--methods adp50`.

## Dataset layout

Use the undistorted [Mip-NeRF 360](https://jonbarron.info/mipnerf360/) and [Tanks & Temples](https://www.tanksandtemples.org/) scenes prepared for 3DGS. Respect the dataset providers' terms. Each scene needs the original images and the matching COLMAP reconstruction.

```text
datasets/
  mip-nerf-360/bicycle/
    images/
    sparse/0/
      cameras.bin
      images.bin
      points3D.bin
  tandt/truck/
    images/
    sparse/0/
```

Use `-i images -r 4` for the nine Mip-NeRF 360 scenes and `-i images -r 1` for Truck and Train. Do not apply the factor of four again to an already downsampled folder. The evaluation split holds out every eighth sorted image, starting with the first.

## Train a baseline and derive budgets

The example creates three new model folders in output/. Start with empty destinations. The project may generate a sparse PLY cache in the dataset folder on its first load, so use a working copy of the dataset.

```bash
set -e
scene=datasets/mip-nerf-360/bicycle
base=output/bicycle_30k_baseline
common=(-s "$scene" -i images -r 4 --eval --seed 42 --iterations 30000 --disable_viewer)
python gaussian-splatting/train.py "${common[@]}" -m "$base"

ply="$base/point_cloud/iteration_30000/point_cloud.ply"
n=$(python -c 'from plyfile import PlyData; import sys; print(PlyData.read(sys.argv[1])["vertex"].count)' "$ply")
adp=(--enable_adp --adp_use_topk --adp_k_neighbors 20)
python gaussian-splatting/train.py "${common[@]}" "${adp[@]}" \
  -m output/bicycle_30k_topk_g1_default --adp_topk_prune_rate 0.03 \
  --adp_topk_importance_threshold 0.3 --adp_topk_min_gaussians "$((n * 70 / 100))"
python gaussian-splatting/train.py "${common[@]}" "${adp[@]}" \
  -m output/bicycle_30k_topk_g2_aggressive --adp_topk_prune_rate 0.05 \
  --adp_topk_importance_threshold 0.2 --adp_topk_min_gaussians "$((n * 50 / 100))"
```

At each density-control event, ADP selects at most the smaller of the scheduled fraction and the excess over the count floor. A subsequent gradient safeguard protects candidates with normalized importance above 1 minus the threshold parameter. The renderer’s size-based pruning can remove additional Gaussians. Compute actual reduction from the final PLY counts. With the archived baseline of 4,656,236, G1's floor is 3,259,365 and G2's is 2,328,118.

## Evaluate held-out images

```bash
for model in output/bicycle_30k_{baseline,topk_g1_default,topk_g2_aggressive}; do
  python gaussian-splatting/render.py -s "$scene" -m "$model" --iteration 30000 --skip_train
  python gaussian-splatting/metrics.py -m "$model"
  python -c 'import json,sys; print(json.load(open(sys.argv[1]))["ours_30000"])' "$model/results.json"
done
```

The metrics script uses VGG LPIPS and may download pretrained weights. It writes results.json and per_view.json in the model directory. Use fresh runs to preserve archived evaluations. Never use the orbit as a test set.

## Measure rendering throughput

Run `python colab/benchmark_table3_colab.py` on Linux with the folders shown above. The script also expects `output/tandt_truck_30k_{baseline,topk_g1_default,topk_g2_aggressive}`. Use ADP_WORKSPACE to point to another root containing datasets/ and output/. The benchmark loads only test cameras, warms up ten views, runs five synchronized passes and excludes PNG writing. It reports the mean FPS, peak allocated GPU memory and raw PLY size to `output/table3_pure_gpu_benchmark.json`. Missing models are skipped. The [archived Table 3 measurements](../experiments/table3_pure_gpu_benchmark.json) remain separate.

## Checks without training

```sh
python -m unittest discover -s tests -v
```

The data and camera tests need only the standard library. CUDA tests additionally require PyTorch, SciPy and a GPU. Full media checks are described in the visualization guide.
