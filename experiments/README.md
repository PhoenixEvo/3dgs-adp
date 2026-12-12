# Experiment records

| File | Scope |
| --- | --- |
| [Mip-NeRF 360](multi_scene_sota_30k_comparison.json) | Nine scenes, quarter resolution, 30k iterations |
| [Tanks & Temples](tandt_30k_comparison.json) | Truck and Train, full resolution, 30k iterations |
| [Component and bandwidth studies](ablation_all_results.json) | Bicycle and Truck at the G2 budget |
| [Table 3 benchmark](table3_pure_gpu_benchmark.json) | NVIDIA L4 rendering throughput, memory and PLY size |
| [Qualitative comparison](qualitative_comparison.png) | Representative held-out views |

For each scene, compute reduction as 100 × (1 − method count / baseline count). The historical fields named `psnr_drop` and `avg_psnr_drop` store signed differences from baseline. Positive values indicate a gain. Compare methods within the same capture and resolution.

The [benchmark script](../colab/benchmark_table3_colab.py) writes new measurements under output/. Run the following command from the repository root to inspect ablation deltas.

```sh
python experiments/compute_ablation_deltas.py experiments/ablation_all_results.json
```

The [orbit](../visualization/README.md) uses novel views with no ground truth. All quantitative image metrics here come from the test split.
