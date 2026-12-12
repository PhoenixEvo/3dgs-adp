# Adaptive Density-Based Geometry Compression for Efficient 3D Gaussian Splatting

**[GTSD 2026](https://gtsd2026.hcmute.edu.vn/) · Nhat-Phat Nguyen, Quoc-Hung Pham, Van-Dung Hoang**

[Video comparisons](https://github.com/PhoenixEvo/3dgs-adp/releases/tag/v1.0.0) · [Reproduce the experiments](docs/reproduction.md) · [Results](experiments/README.md) · [Citation](CITATION.cff)

![Bicycle scene with a white bicycle leaning against a black park bench, rendered from the baseline 3DGS checkpoint](assets/bicycle.webp)

*Bicycle, Mip-NeRF 360. Frame 0 of the shared camera path. Download the synchronized [G1 comparison](https://github.com/PhoenixEvo/3dgs-adp/releases/download/v1.0.0/bicycle-baseline-vs-adp30.mp4) or [G2 comparison](https://github.com/PhoenixEvo/3dgs-adp/releases/download/v1.0.0/bicycle-baseline-vs-adp50.mp4) to inspect both reconstructions through a full orbit.*

## What ADP changes

Adaptive Density Pruning (ADP) reduces the number of primitives during 3D Gaussian Splatting training. It estimates how tightly Gaussians cluster, ranks redundant candidates and limits removal at each densification step. The resulting PLY files use the regular 3DGS representation and renderer.

1. Find the 20 nearest neighbors of each center and use the median neighbor distance as the local Gaussian kernel bandwidth.
2. Combine normalized density and inverse opacity with weights 0.6 and 0.4. Multiply by one minus normalized gradient magnitude to reduce the priority of important primitives.
3. Select the highest scoring candidates up to the step budget. Protect high-gradient primitives and respect the lower count limit during this selection.

See [neighbor search](adp/knn_search.py), [density estimation](adp/kde.py), [pruning](adp/density_pruning.py) and [3DGS integration](gaussian-splatting/scene/gaussian_model.py).

## Results

The paper reports the following means after 30,000 iterations. Mip-NeRF 360 uses nine scenes at quarter resolution. Tanks & Temples uses Truck and Train at full resolution. PSNR is in dB. Higher PSNR and SSIM and lower LPIPS indicate better reconstruction.

| Dataset | Method | PSNR ↑ | SSIM ↑ | LPIPS ↓ | Gaussians (M) ↓ |
| --- | --- | ---: | ---: | ---: | ---: |
| Mip-NeRF 360 | 3DGS | 28.10 | 0.834 | 0.166 | 2.53 |
| | ADP-G1 | **28.13** | **0.835** | 0.168 | 1.77 |
| | ADP-G2 | 28.03 | 0.833 | 0.177 | 1.26 |
| Tanks & Temples | 3DGS | 23.67 | 0.853 | **0.170** | 1.57 |
| | ADP-G1 | 23.83 | **0.854** | 0.172 | 1.10 |
| | ADP-G2 | **24.02** | 0.853 | 0.180 | 0.79 |

### Bicycle at 1236 × 822

| Method | Gaussians | Measured reduction | PSNR | SSIM | LPIPS | GPU FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 3DGS | 4,656,236 | — | 25.7030 | 0.7801 | 0.2016 | 27.8 |
| ADP-G1 | 3,259,198 | 30.0036% | 25.7392 | 0.7823 | 0.2048 | 44.3 |
| ADP-G2 | 2,327,911 | 50.0044% | 25.7495 | 0.7782 | 0.2193 | 65.1 |

On Bicycle, G2 halves the uncompressed PLY size from 1,101.2 to 550.6 MiB. PSNR rises slightly while SSIM and LPIPS worsen. The FPS column measures rendering on an NVIDIA L4 after warmup, excluding image I/O. The [scene records](experiments/multi_scene_sota_30k_comparison.json) and [benchmark runs](experiments/table3_pure_gpu_benchmark.json) provide the underlying values.

[View the full qualitative comparison across Bicycle, Kitchen and Truck](experiments/qualitative_comparison.png)

## Getting started

Use an NVIDIA GPU with CUDA and matched PyTorch and torchvision builds. The [reproduction guide](docs/reproduction.md) covers extension builds, data layout, G1/G2 budgets, held-out evaluation and the Table 3 benchmark. The [visualization guide](visualization/README.md) covers camera fitting, preview review, encoding and validation. The [release ZIP](https://github.com/PhoenixEvo/3dgs-adp/releases/download/v1.0.0/bicycle.zip) includes desktop and mobile videos, posters, trajectory, metadata and validation checks. Checkpoints and datasets are separate.

## Citation

```bibtex
@inproceedings{nguyen2026adp,
  author    = {Nguyen, Nhat-Phat and Pham, Quoc-Hung and Hoang, Van-Dung},
  title     = {Adaptive Density-Based Geometry Compression for Efficient {3D} Gaussian Splatting},
  booktitle = {8th International Conference on Green Technology and Sustainable Development (GTSD)},
  year      = {2026}
}
```

## Acknowledgements and terms

This work builds on [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting) by Kerbl et al. See the [Inria notice](LICENSE.txt) and [full Gaussian Splatting license](gaussian-splatting/LICENSE.md) for the research and non-commercial use terms. Bundled components retain their own license files. Please cite the original 3DGS work and the datasets used in your experiments.
