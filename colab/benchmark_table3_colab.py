"""
Fast Pure-GPU Rendering FPS & Storage Benchmark for GTSD 2026 Table 3.

Loads ONLY test cameras once per scene (skipping training image loading), then
loads each model's iteration_30000/point_cloud.ply directly and measures:
  1. Exact point_cloud.ply size (bytes / MiB / decimal MB) and full output
     directory size breakdown via `du -sb`.
  2. Pure GPU rasterization FPS (no PNG encoding / disk I/O), with 10 warmup
     frames and torch.cuda.synchronize() averaged over 5 full passes of test views.
"""

import json
import os
import subprocess
import sys
import time
import types
from argparse import ArgumentParser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = Path(os.environ.get("ADP_WORKSPACE", ROOT))
GS_REPO = ROOT / "gaussian-splatting"

if str(GS_REPO) not in sys.path:
    sys.path.insert(0, str(GS_REPO))

try:
    from simple_knn._C import distCUDA2  # noqa: F401
except ImportError:
    mod_pkg = types.ModuleType("simple_knn")
    mod_c = types.ModuleType("simple_knn._C")
    mod_c.distCUDA2 = lambda *a, **kw: None
    mod_pkg._C = mod_c
    sys.modules["simple_knn"] = mod_pkg
    sys.modules["simple_knn._C"] = mod_c

import math
import torch
from arguments import ModelParams, PipelineParams
from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer
from scene.gaussian_model import GaussianModel
from scene.dataset_readers import sceneLoadTypeCallbacks
from utils.camera_utils import cameraList_from_camInfos

SUPPORTS_AA = "antialiasing" in GaussianRasterizationSettings._fields


def render_fast(viewpoint_camera, pc: GaussianModel, pipe, bg_color: torch.Tensor):
    screenspace_points = torch.zeros_like(pc.get_xyz, dtype=pc.get_xyz.dtype, device="cuda")
    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)

    kwargs = dict(
        image_height=int(viewpoint_camera.image_height),
        image_width=int(viewpoint_camera.image_width),
        tanfovx=tanfovx,
        tanfovy=tanfovy,
        bg=bg_color,
        scale_modifier=1.0,
        viewmatrix=viewpoint_camera.world_view_transform,
        projmatrix=viewpoint_camera.full_proj_transform,
        sh_degree=pc.active_sh_degree,
        campos=viewpoint_camera.camera_center,
        prefiltered=False,
        debug=pipe.debug,
    )
    if SUPPORTS_AA:
        kwargs["antialiasing"] = pipe.antialiasing

    rasterizer = GaussianRasterizer(raster_settings=GaussianRasterizationSettings(**kwargs))
    out = rasterizer(
        means3D=pc.get_xyz,
        means2D=screenspace_points,
        shs=pc.get_features,
        colors_precomp=None,
        opacities=pc.get_opacity,
        scales=pc.get_scaling,
        rotations=pc.get_rotation,
        cov3D_precomp=None,
    )
    return out[0]


TARGETS = [
    {
        "scene": "Bicycle",
        "dataset": WORKSPACE / "datasets" / "mip-nerf-360" / "bicycle",
        "resolution": 4,
        "models": {
            "Baseline": WORKSPACE / "output" / "bicycle_30k_baseline",
            "ADP-G1": WORKSPACE / "output" / "bicycle_30k_topk_g1_default",
            "ADP-G2": WORKSPACE / "output" / "bicycle_30k_topk_g2_aggressive",
        },
    },
    {
        "scene": "Truck",
        "dataset": WORKSPACE / "datasets" / "tandt" / "truck",
        "resolution": 1,
        "models": {
            "Baseline": WORKSPACE / "output" / "tandt_truck_30k_baseline",
            "ADP-G1": WORKSPACE / "output" / "tandt_truck_30k_topk_g1_default",
            "ADP-G2": WORKSPACE / "output" / "tandt_truck_30k_topk_g2_aggressive",
        },
    },
]


def du_bytes(path: Path) -> int:
    out = subprocess.check_output(["du", "-sb", str(path)], text=True).strip()
    return int(out.split()[0])


def dir_breakdown_mib(model_dir: Path) -> dict:
    breakdown = {}
    for entry in sorted(model_dir.iterdir()):
        size_b = du_bytes(entry)
        breakdown[entry.name] = round(size_b / (1024 * 1024), 2)
    return breakdown


def load_test_cameras_only(dataset_path: Path, resolution: int):
    parser = ArgumentParser()
    lp = ModelParams(parser, sentinel=False)
    pp = PipelineParams(parser)
    args = parser.parse_args([
        "-s", str(dataset_path),
        "-m", str(dataset_path),
        "-r", str(resolution),
        "--eval",
    ])
    dataset_args = lp.extract(args)
    pipe_args = pp.extract(args)

    scene_info = sceneLoadTypeCallbacks["Colmap"](
        dataset_args.source_path,
        dataset_args.images,
        dataset_args.depths,
        dataset_args.eval,
        dataset_args.train_test_exp,
    )
    views = cameraList_from_camInfos(
        scene_info.test_cameras, 1.0, dataset_args, scene_info.is_nerf_synthetic, True
    )
    return dataset_args, pipe_args, views


def benchmark_ply(model_path: Path, dataset_args, pipe_args, views, iteration: int = 30000, repeats: int = 5):
    ply_path = model_path / "point_cloud" / f"iteration_{iteration}" / "point_cloud.ply"
    if not ply_path.exists():
        print(f"  [SKIP] Missing {ply_path}", flush=True)
        return None

    ply_bytes = ply_path.stat().st_size
    total_dir_bytes = du_bytes(model_path)
    breakdown = dir_breakdown_mib(model_path)

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    with torch.no_grad():
        gaussians = GaussianModel(dataset_args.sh_degree)
        gaussians.load_ply(str(ply_path))
        num_gaussians = gaussians.get_xyz.shape[0]
        bg_color = [1, 1, 1] if dataset_args.white_background else [0, 0, 0]
        background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

        # Warmup (10 renders)
        for i in range(min(10, len(views))):
            _ = render_fast(views[i], gaussians, pipe_args, background)
        torch.cuda.synchronize()

        # Timed pure-GPU rendering (no save_image / CPU copy)
        fps_runs = []
        for _ in range(repeats):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for view in views:
                _ = render_fast(view, gaussians, pipe_args, background)
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            fps_runs.append(len(views) / dt)

        peak_mem_mib = torch.cuda.max_memory_allocated() / (1024 * 1024)
        del gaussians
        torch.cuda.empty_cache()

    avg_fps = sum(fps_runs) / len(fps_runs)
    return {
        "gaussians": int(num_gaussians),
        "test_views": len(views),
        "img_wh": [int(views[0].image_width), int(views[0].image_height)],
        "ply_mb_decimal": round(ply_bytes / 1e6, 2),
        "ply_mib": round(ply_bytes / (1024 * 1024), 2),
        "bytes_per_gaussian": round(ply_bytes / max(1, num_gaussians), 2),
        "dir_mb_decimal": round(total_dir_bytes / 1e6, 2),
        "dir_mib": round(total_dir_bytes / (1024 * 1024), 2),
        "dir_breakdown_mib": breakdown,
        "pure_gpu_fps_mean": round(avg_fps, 1),
        "pure_gpu_fps_runs": [round(x, 1) for x in fps_runs],
        "peak_vram_mib": round(peak_mem_mib, 1),
    }


def main():
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"GPU: {gpu_name} | supports_aa={SUPPORTS_AA}", flush=True)
    print(f"Workspace: {WORKSPACE}\n", flush=True)

    results = {"gpu": gpu_name, "scenes": {}}
    for item in TARGETS:
        scene_name = item["scene"]
        print("=" * 72, flush=True)
        print(f"SCENE: {scene_name} (res=1/{item['resolution']})", flush=True)
        print("=" * 72, flush=True)

        t_cam = time.perf_counter()
        dataset_args, pipe_args, views = load_test_cameras_only(item["dataset"], item["resolution"])
        print(
            f"Loaded {len(views)} test views ({views[0].image_width}x{views[0].image_height}) "
            f"in {time.perf_counter()-t_cam:.1f}s",
            flush=True,
        )

        scene_res = {}
        for label, mpath in item["models"].items():
            print(f"\n[{label}] {mpath}", flush=True)
            if not mpath.exists():
                print("  [SKIP] Folder does not exist", flush=True)
                continue
            res = benchmark_ply(mpath, dataset_args, pipe_args, views)
            if res:
                scene_res[label] = res
                print(
                    f"  #G={res['gaussians']:,} | .ply={res['ply_mib']:.1f} MiB ({res['ply_mb_decimal']:.1f} MB) | "
                    f"dir={res['dir_mib']:.1f} MiB ({res['dir_mb_decimal']:.1f} MB) | "
                    f"Pure GPU FPS={res['pure_gpu_fps_mean']:.1f} (runs={res['pure_gpu_fps_runs']}) | "
                    f"Peak VRAM={res['peak_vram_mib']:.1f} MiB",
                    flush=True,
                )
                print(f"  Dir breakdown (MiB): {res['dir_breakdown_mib']}", flush=True)
        results["scenes"][scene_name] = scene_res

    out_json = WORKSPACE / "output" / "table3_pure_gpu_benchmark.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\n[OK] Saved benchmark JSON to {out_json}", flush=True)

    print("\n--- SUMMARY (Baseline vs ADP-G2) ---", flush=True)
    for scene_name, sdata in results["scenes"].items():
        if "Baseline" in sdata and "ADP-G2" in sdata:
            b, g2 = sdata["Baseline"], sdata["ADP-G2"]
            ply_chg = (g2["ply_mib"] - b["ply_mib"]) / b["ply_mib"] * 100
            fps_chg = (g2["pure_gpu_fps_mean"] - b["pure_gpu_fps_mean"]) / b["pure_gpu_fps_mean"] * 100
            print(f"{scene_name}: .ply {b['ply_mib']:.1f} -> {g2['ply_mib']:.1f} MiB ({ply_chg:+.1f}%) | FPS {b['pure_gpu_fps_mean']:.1f} -> {g2['pure_gpu_fps_mean']:.1f} ({fps_chg:+.1f}%)", flush=True)


if __name__ == "__main__":
    main()
