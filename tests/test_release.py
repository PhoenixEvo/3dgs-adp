"""Regression checks for the GTSD results and the public camera path."""
import hashlib
import json
import math
from pathlib import Path
import statistics
import unittest

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    return json.loads((ROOT / name).read_bytes())


class ReleaseTests(unittest.TestCase):
    def test_orbit(self):
        cam = ROOT / "visualization/camera_path.json"
        self.assertEqual(hashlib.sha256(cam.read_bytes()).hexdigest(),
                         "cac6f1d80250801b5d6780e762e67dc8b8a419fe72019dbda0561bd43c18d2dc")
        data = load("visualization/camera_path.json")
        self.assertEqual(data["resolution"], [1280, 720])
        poses = data["frames"]
        self.assertEqual([p["degrees"] for p in poses], list(range(0,360,2)))
        centers = [tuple(row[3] for row in p["c2w"][:3]) for p in poses]
        self.assertEqual(len(set(centers)), 180)
        steps = [math.dist(a,b) for a,b in zip(centers, centers[1:] + centers[:1])]
        self.assertLess(max(steps)/min(steps), 1.2)
        for m in load("visualization/sources.json").values():
            self.assertEqual(m["files"]["cameras.json"], data["camera_sha256"])

    def test_scene_averages(self):
        for filename, expected in [
            ("multi_scene_sota_30k_comparison", [(28.10,.834,.166), (28.13,.835,.168), (28.03,.833,.177)]),
            ("tandt_30k_comparison", [(23.67,.853,.170), (23.83,.854,.172), (24.02,.853,.180)])]:
            dataset = load(f"experiments/{filename}.json")
            suffix = " (Ours)" if filename.startswith("tandt") else ""
            self.assertEqual(len(dataset["results"]), 2 if suffix else 9)
            for label, values in zip(["Baseline","ADP G1"+suffix,"ADP G2"+suffix],expected):
                for metric, places, value in zip(["psnr","ssim","lpips"],[2,3,3],values):
                    mean = statistics.mean(x[label][metric] for x in dataset["results"].values())
                    self.assertEqual(round(mean,places), value)

    def test_bicycle_counts_and_table3(self):
        row = load("experiments/multi_scene_sota_30k_comparison.json")["results"]["bicycle"]
        perf = load("experiments/table3_pure_gpu_benchmark.json")["scenes"]
        for method, count in zip(["Baseline","ADP G1","ADP G2"],[4656236,3259198,2327911]):
            self.assertEqual(row[method]["gaussians"], count)
            self.assertEqual(perf["Bicycle"][method.replace(" ","-")]["gaussians"], count)
        for scene, base, g2 in [("Bicycle",27.8,65.1), ("Truck",61.7,125.9)]:
            self.assertEqual(perf[scene]["Baseline"]["pure_gpu_fps_mean"],base)
            self.assertEqual(perf[scene]["ADP-G2"]["pure_gpu_fps_mean"],g2)

    def test_pruning_budget(self):
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch unavailable")
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")
        from adp import compute_adaptive_density_mask
        torch.manual_seed(42)
        xyz = torch.rand(1024, 3, device="cuda", requires_grad=True)
        opacity = torch.rand(1024, 1, device="cuda", requires_grad=True)
        for floor, expected in [(1024,0), (1012,12), (500,51)]:
            mask = compute_adaptive_density_mask(xyz,opacity,use_topk=True,
                    gradients=torch.zeros_like(opacity),topk_prune_rate=.05,
                    topk_min_gaussians=floor)
            self.assertEqual(mask.dtype,torch.bool)
            self.assertEqual(mask.shape,(1024,))
            self.assertEqual(int(mask.sum()),expected)
            self.assertFalse(mask.requires_grad)
