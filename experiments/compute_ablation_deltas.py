#!/usr/bin/env python3
"""
Compute ablation study deltas relative to baseline for LaTeX table generation.
"""
import json
import sys

def compute_ablation_deltas(json_file):
    """Compute PSNR deltas relative to baseline from ablation results."""
    with open(json_file, 'r') as f:
        data = json.load(f)

    print("=== Ablation Study Analysis ===")
    print()

    # Component Analysis
    print("Component Analysis (vs Random baseline):")
    comp_results = data['ablation1']['results']

    for scene in ['bicycle', 'truck']:
        if scene in comp_results:
            baseline_psnr = comp_results[scene]['Random']['psnr']
            print(f"\n{scene.upper()}:")
            for variant in ['Density_Only', 'Density_Opacity']:
                if variant in comp_results[scene]:
                    delta = comp_results[scene][variant]['psnr'] - baseline_psnr
                    print(f"  {variant}: {delta:+.3f} dB")

    # Kernel Bandwidth Analysis
    print("\n\nKernel Bandwidth Analysis (vs best fixed bandwidth):")
    bw_results = data['ablation6']['results']

    for scene in ['bicycle', 'truck']:
        if scene in bw_results:
            # Find best fixed bandwidth
            fixed_psnrs = {k: v['psnr'] for k, v in bw_results[scene].items()}
            best_fixed = max(fixed_psnrs.values())
            print(f"\n{scene.upper()} (best fixed: {best_fixed:.2f}):")

            # Compare adaptive (default ADP)
            if scene in data['default_adp']['results']:
                adaptive_psnr = data['default_adp']['results'][scene]['psnr']
                delta = adaptive_psnr - best_fixed
                print(f"  ADP: {delta:+.3f} dB")

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python compute_ablation_deltas.py <ablation_results.json>")
        sys.exit(1)

    compute_ablation_deltas(sys.argv[1])