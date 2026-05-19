"""
Compare Baseline vs ADP Results

This script helps compare experiment results and generate comparison tables.
"""

import json
import os
from pathlib import Path
from typing import Dict, List, Optional


def load_baseline_results() -> Dict:
    """Load baseline results from markdown file or JSON."""
    baseline_file = Path(__file__).parent / "baseline_results.md"
    
    # Parse from markdown (simple parsing)
    baseline = {
        'psnr': 26.2463875,
        'ssim': 0.8145228,
        'lpips': 0.1882247,
        'iterations': 7000,
        'scene': 'bicycle',
        'method': 'baseline'
    }
    
    # Try to load from JSON if exists
    json_file = Path(__file__).parent / "baseline_results.json"
    if json_file.exists():
        with open(json_file, 'r') as f:
            baseline = json.load(f)
    
    return baseline


def load_adp_results(experiment_dir: str) -> Optional[Dict]:
    """Load ADP experiment results from output directory."""
    experiment_path = Path(experiment_dir)
    
    # Look for metrics.json or parse from metrics output
    metrics_file = experiment_path / "metrics.json"
    if metrics_file.exists():
        with open(metrics_file, 'r') as f:
            return json.load(f)
    
    # Try to parse from metrics.txt if exists
    metrics_txt = experiment_path / "metrics.txt"
    if metrics_txt.exists():
        return parse_metrics_txt(metrics_txt)
    
    return None


def parse_metrics_txt(file_path: Path) -> Dict:
    """Parse metrics from text file (output of metrics.py)."""
    metrics = {}
    
    with open(file_path, 'r') as f:
        for line in f:
            if 'PSNR' in line:
                try:
                    metrics['psnr'] = float(line.split(':')[-1].strip())
                except:
                    pass
            elif 'SSIM' in line:
                try:
                    metrics['ssim'] = float(line.split(':')[-1].strip())
                except:
                    pass
            elif 'LPIPS' in line:
                try:
                    metrics['lpips'] = float(line.split(':')[-1].strip())
                except:
                    pass
    
    return metrics


def count_gaussians(output_dir: str) -> int:
    """Count Gaussians from PLY file."""
    output_path = Path(output_dir)
    pc_folder = output_path / "point_cloud"
    
    if not pc_folder.exists():
        return 0
    
    iterations = [d for d in pc_folder.iterdir() if d.name.startswith('iteration_')]
    if not iterations:
        return 0
    
    latest = sorted(iterations, key=lambda x: int(x.name.split('_')[1]))[-1]
    ply_file = latest / "point_cloud.ply"
    
    if not ply_file.exists():
        return 0
    
    try:
        with open(ply_file, 'rb') as f:
            for line in f:
                line = line.decode('utf-8', errors='ignore').strip()
                if line.startswith('element vertex'):
                    return int(line.split()[-1])
    except:
        pass
    
    return 0


def compare_results(baseline: Dict, adp: Dict, adp_config: Dict = None) -> Dict:
    """Compare baseline vs ADP results."""
    comparison = {
        'baseline': baseline,
        'adp': adp,
        'config': adp_config or {},
        'metrics': {}
    }
    
    # Calculate differences
    if 'psnr' in baseline and 'psnr' in adp:
        comparison['metrics']['psnr_drop'] = baseline['psnr'] - adp['psnr']
        comparison['metrics']['psnr_relative'] = (baseline['psnr'] - adp['psnr']) / baseline['psnr'] * 100
    
    if 'ssim' in baseline and 'ssim' in adp:
        comparison['metrics']['ssim_drop'] = baseline['ssim'] - adp['ssim']
        comparison['metrics']['ssim_relative'] = (baseline['ssim'] - adp['ssim']) / baseline['ssim'] * 100
    
    if 'lpips' in baseline and 'lpips' in adp:
        comparison['metrics']['lpips_increase'] = adp['lpips'] - baseline['lpips']
        comparison['metrics']['lpips_relative'] = (adp['lpips'] - baseline['lpips']) / baseline['lpips'] * 100
    
    # Gaussian reduction
    if 'num_gaussians' in baseline and 'num_gaussians' in adp:
        comparison['metrics']['gaussian_reduction'] = baseline['num_gaussians'] - adp['num_gaussians']
        comparison['metrics']['gaussian_reduction_pct'] = (baseline['num_gaussians'] - adp['num_gaussians']) / baseline['num_gaussians'] * 100
    
    # Success criteria check
    comparison['success'] = check_success_criteria(comparison['metrics'])
    
    return comparison


def check_success_criteria(metrics: Dict) -> Dict:
    """Check if results meet success criteria."""
    success = {
        'psnr_ok': metrics.get('psnr_drop', 999) < 0.25,
        'ssim_ok': metrics.get('ssim_drop', 999) < 0.005,
        'lpips_ok': metrics.get('lpips_increase', 999) < 0.002,
        'reduction_ok': metrics.get('gaussian_reduction_pct', 0) >= 10,
        'overall': False
    }
    
    success['overall'] = (
        success['psnr_ok'] and 
        success['ssim_ok'] and 
        success['lpips_ok'] and 
        success['reduction_ok']
    )
    
    return success


def print_comparison_table(comparisons: List[Dict]):
    """Print comparison table for multiple experiments."""
    print("\n" + "="*100)
    print("BASELINE vs ADP COMPARISON")
    print("="*100)
    
    # Header
    print(f"\n{'Config':<20} {'PSNR (dB)':<15} {'SSIM':<12} {'LPIPS':<12} {'Gaussians':<15} {'Reduction':<12} {'Status':<10}")
    print("-"*100)
    
    # Baseline row
    baseline = comparisons[0]['baseline']
    print(f"{'Baseline':<20} "
          f"{baseline.get('psnr', 0):<15.2f} "
          f"{baseline.get('ssim', 0):<12.4f} "
          f"{baseline.get('lpips', 0):<12.4f} "
          f"{baseline.get('num_gaussians', 0):<15,} "
          f"{'0%':<12} "
          f"{'Reference':<10}")
    
    # ADP rows
    for comp in comparisons:
        config_name = comp['config'].get('name', 'unknown')
        adp = comp['adp']
        metrics = comp['metrics']
        success = comp['success']
        
        status = "✓ PASS" if success['overall'] else "✗ FAIL"
        
        reduction_pct = metrics.get('gaussian_reduction_pct', 0)
        psnr_drop = metrics.get('psnr_drop', 0)
        
        print(f"{config_name:<20} "
              f"{adp.get('psnr', 0):<15.2f} "
              f"{adp.get('ssim', 0):<12.4f} "
              f"{adp.get('lpips', 0):<12.4f} "
              f"{adp.get('num_gaussians', 0):<15,} "
              f"{reduction_pct:<11.1f}% "
              f"{status:<10}")
        
        # Show drops
        if psnr_drop > 0:
            print(f"  └─ PSNR drop: {psnr_drop:.3f} dB, "
                  f"SSIM drop: {metrics.get('ssim_drop', 0):.4f}, "
                  f"LPIPS +{metrics.get('lpips_increase', 0):.4f}")
    
    print("\n" + "="*100)
    print("Success Criteria:")
    print("  ✓ PSNR drop < 0.25 dB")
    print("  ✓ SSIM drop < 0.005")
    print("  ✓ LPIPS increase < 0.002")
    print("  ✓ Gaussian reduction >= 10%")
    print("="*100)


def generate_paper_table(comparisons: List[Dict], output_file: str = "paper_table.md"):
    """Generate LaTeX/Markdown table for paper."""
    output_path = Path(__file__).parent / output_file
    
    with open(output_path, 'w') as f:
        f.write("# Results Table for Paper\n\n")
        f.write("## Bicycle Scene (7k iterations)\n\n")
        f.write("| Method | PSNR (dB) | SSIM | LPIPS | Gaussians | Reduction |\n")
        f.write("|--------|-----------|------|-------|-----------|-----------|\n")
        
        # Baseline
        baseline = comparisons[0]['baseline']
        f.write(f"| Baseline | {baseline.get('psnr', 0):.2f} | "
                f"{baseline.get('ssim', 0):.4f} | "
                f"{baseline.get('lpips', 0):.4f} | "
                f"{baseline.get('num_gaussians', 0):,} | - |\n")
        
        # ADP configs
        for comp in comparisons:
            config_name = comp['config'].get('name', 'unknown')
            adp = comp['adp']
            metrics = comp['metrics']
            reduction_pct = metrics.get('gaussian_reduction_pct', 0)
            
            f.write(f"| {config_name} | {adp.get('psnr', 0):.2f} | "
                    f"{adp.get('ssim', 0):.4f} | "
                    f"{adp.get('lpips', 0):.4f} | "
                    f"{adp.get('num_gaussians', 0):,} | "
                    f"{reduction_pct:.1f}% |\n")
    
    print(f"\nPaper table saved to: {output_path}")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Compare baseline vs ADP results")
    parser.add_argument("--baseline", type=str, help="Baseline output directory")
    parser.add_argument("--adp", type=str, nargs="+", help="ADP output directories")
    parser.add_argument("--configs", type=str, nargs="+", help="Config names for ADP experiments")
    parser.add_argument("--paper", action="store_true", help="Generate paper table")
    
    args = parser.parse_args()
    
    # Load baseline
    baseline_results = load_baseline_results()
    
    if args.baseline:
        baseline_results['num_gaussians'] = count_gaussians(args.baseline)
    
    # Load ADP results
    comparisons = []
    
    if args.adp:
        configs = args.configs or [f"adp_{i}" for i in range(len(args.adp))]
        
        for adp_dir, config_name in zip(args.adp, configs):
            adp_results = load_adp_results(adp_dir)
            if adp_results:
                adp_results['num_gaussians'] = count_gaussians(adp_dir)
                adp_results['method'] = 'adp'
                
                # Try to infer config from directory name
                config = {'name': config_name}
                if 't001' in config_name or 'threshold_0.01' in adp_dir:
                    config['threshold'] = 0.01
                elif 't002' in config_name or 'threshold_0.02' in adp_dir:
                    config['threshold'] = 0.02
                elif 't003' in config_name or 'threshold_0.03' in adp_dir:
                    config['threshold'] = 0.03
                
                comparison = compare_results(baseline_results, adp_results, config)
                comparisons.append(comparison)
    
    # Print comparison
    if comparisons:
        print_comparison_table(comparisons)
        
        if args.paper:
            generate_paper_table(comparisons)
    else:
        print("No ADP results found. Run experiments first!")

