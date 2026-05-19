"""
ADP Hyperparameter Search Script

This script runs multiple ADP configurations and collects metrics for comparison.
Designed for Google Colab but can run locally too.

Usage:
    python run_experiment.py --scene bicycle --iterations 7000 --config quick_screening
"""

import os
import sys
import subprocess
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

# Experiment configurations
EXPERIMENT_CONFIGS = {
    'quick_screening': [
        # Lower absolute thresholds
        {'name': 'adp_t001', 'threshold': 0.01, 'combine_opacity': True, 'k': 20},
        {'name': 'adp_t002', 'threshold': 0.02, 'combine_opacity': True, 'k': 20},
        {'name': 'adp_t003', 'threshold': 0.03, 'combine_opacity': True, 'k': 20},
        {'name': 'adp_t005', 'threshold': 0.05, 'combine_opacity': True, 'k': 20},
        
        # Pure density (no opacity check)
        {'name': 'adp_t005_pure', 'threshold': 0.05, 'combine_opacity': False, 'k': 20},
        {'name': 'adp_t008_pure', 'threshold': 0.08, 'combine_opacity': False, 'k': 20},
        
        # Different k values
        {'name': 'adp_k15', 'threshold': 0.03, 'combine_opacity': True, 'k': 15},
        {'name': 'adp_k30', 'threshold': 0.03, 'combine_opacity': True, 'k': 30},
    ],
    
    'focused_tuning': [
        # Fine-tune around best threshold (example: 0.03)
        {'name': 'adp_t025', 'threshold': 0.025, 'combine_opacity': True, 'k': 20},
        {'name': 'adp_t027', 'threshold': 0.027, 'combine_opacity': True, 'k': 20},
        {'name': 'adp_t030', 'threshold': 0.03, 'combine_opacity': True, 'k': 20},
        {'name': 'adp_t033', 'threshold': 0.033, 'combine_opacity': True, 'k': 20},
        {'name': 'adp_t035', 'threshold': 0.035, 'combine_opacity': True, 'k': 20},
    ],
    
    'baseline': [
        {'name': 'baseline', 'threshold': None, 'combine_opacity': None, 'k': None},
    ]
}


def run_training(
    scene_path: str,
    output_path: str,
    iterations: int,
    config: Dict,
    repo_path: str = "gaussian-splatting"
) -> Tuple[bool, str]:
    """
    Run training with given configuration.
    
    Returns:
        (success, output_message)
    """
    cmd = [
        "python", "train.py",
        "-s", scene_path,
        "-m", output_path,
        "--iterations", str(iterations),
        "--test_iterations", str(iterations // 2), str(iterations),
        "--save_iterations", str(iterations // 2), str(iterations),
        "--checkpoint_iterations", str(int(iterations * 0.7)),
        "--disable_viewer",
        "--resolution", "2"
    ]
    
    # Add ADP flags if enabled
    if config.get('threshold') is not None:
        cmd.extend(["--enable_adp"])
        cmd.extend(["--adp_k_neighbors", str(config['k'])])
        cmd.extend(["--adp_density_threshold", str(config['threshold'])])
        if config.get('combine_opacity', True):
            cmd.extend(["--adp_combine_opacity"])
    
    print(f"\n{'='*60}")
    print(f"Running: {config['name']}")
    print(f"{'='*60}")
    print(f"Command: {' '.join(cmd)}")
    print(f"Output: {output_path}")
    print()
    
    start_time = time.time()
    
    try:
        result = subprocess.run(
            cmd,
            cwd=repo_path,
            capture_output=True,
            text=True,
            check=True
        )
        elapsed = time.time() - start_time
        
        # Extract pruning stats from output
        pruning_stats = extract_pruning_stats(result.stdout)
        
        return True, f"Success in {elapsed/60:.1f} min\n{pruning_stats}"
    except subprocess.CalledProcessError as e:
        elapsed = time.time() - start_time
        return False, f"Failed after {elapsed/60:.1f} min\nError: {e.stderr}"


def extract_pruning_stats(output: str) -> str:
    """Extract ADP pruning statistics from training output."""
    lines = output.split('\n')
    stats = []
    
    for line in lines:
        if 'ADP:' in line:
            stats.append(line.strip())
    
    if stats:
        return '\n'.join(stats[-5:])  # Last 5 pruning logs
    return "No pruning stats found"


def get_metrics(output_path: str, repo_path: str = "gaussian-splatting") -> Dict:
    """
    Run render.py and metrics.py, extract metrics.
    
    Returns:
        Dictionary with metrics (PSNR, SSIM, LPIPS, etc.)
    """
    metrics = {}
    
    # Find latest checkpoint
    pc_folder = Path(output_path) / "point_cloud"
    if not pc_folder.exists():
        return metrics
    
    iterations = [d for d in pc_folder.iterdir() if d.name.startswith('iteration_')]
    if not iterations:
        return metrics
    
    latest = sorted(iterations, key=lambda x: int(x.name.split('_')[1]))[-1]
    iteration = int(latest.name.split('_')[1])
    
    # Render
    try:
        subprocess.run(
            ["python", "render.py", "-m", output_path, "--iteration", str(iteration)],
            cwd=repo_path,
            capture_output=True,
            check=True
        )
    except subprocess.CalledProcessError as e:
        print(f"Warning: Render failed: {e}")
        return metrics
    
    # Metrics
    try:
        result = subprocess.run(
            ["python", "metrics.py", "-m", output_path],
            cwd=repo_path,
            capture_output=True,
            text=True,
            check=True
        )
        
        # Parse metrics from output
        metrics = parse_metrics_output(result.stdout)
        
        # Count Gaussians
        ply_file = latest / "point_cloud.ply"
        if ply_file.exists():
            metrics['num_gaussians'] = count_gaussians_in_ply(ply_file)
        
    except subprocess.CalledProcessError as e:
        print(f"Warning: Metrics failed: {e}")
    
    return metrics


def parse_metrics_output(output: str) -> Dict:
    """Parse PSNR, SSIM, LPIPS from metrics.py output."""
    metrics = {}
    
    for line in output.split('\n'):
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


def count_gaussians_in_ply(ply_path: Path) -> int:
    """Count number of vertices (Gaussians) in PLY file."""
    try:
        with open(ply_path, 'rb') as f:
            for line in f:
                line = line.decode('utf-8', errors='ignore').strip()
                if line.startswith('element vertex'):
                    return int(line.split()[-1])
    except:
        pass
    return 0


def run_experiment_set(
    scene_path: str,
    output_base: str,
    iterations: int,
    config_name: str,
    repo_path: str = "gaussian-splatting"
) -> List[Dict]:
    """
    Run a set of experiments and collect results.
    
    Returns:
        List of result dictionaries
    """
    configs = EXPERIMENT_CONFIGS.get(config_name, [])
    results = []
    
    for config in configs:
        output_path = os.path.join(output_base, config['name'])
        
        # Run training
        success, message = run_training(
            scene_path, output_path, iterations, config, repo_path
        )
        
        result = {
            'name': config['name'],
            'config': config,
            'success': success,
            'message': message,
            'metrics': {}
        }
        
        # Get metrics if training succeeded
        if success:
            result['metrics'] = get_metrics(output_path, repo_path)
        
        results.append(result)
        
        # Save intermediate results
        save_results(results, output_base, config_name)
    
    return results


def save_results(results: List[Dict], output_base: str, config_name: str):
    """Save results to JSON file."""
    results_file = os.path.join(output_base, f"results_{config_name}.json")
    
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\nResults saved to: {results_file}")


def print_summary(results: List[Dict]):
    """Print summary table of results."""
    print(f"\n{'='*80}")
    print("EXPERIMENT SUMMARY")
    print(f"{'='*80}")
    
    print(f"\n{'Name':<20} {'Success':<10} {'Gaussians':<12} {'PSNR':<8} {'SSIM':<8} {'LPIPS':<8}")
    print("-" * 80)
    
    for r in results:
        name = r['name']
        success = "✓" if r['success'] else "✗"
        g = r['metrics'].get('num_gaussians', 0)
        psnr = r['metrics'].get('psnr', 0.0)
        ssim = r['metrics'].get('ssim', 0.0)
        lpips = r['metrics'].get('lpips', 0.0)
        
        print(f"{name:<20} {success:<10} {g:<12,} {psnr:<8.2f} {ssim:<8.3f} {lpips:<8.3f}")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Run ADP hyperparameter experiments")
    parser.add_argument("--scene", type=str, required=True, help="Scene path")
    parser.add_argument("--output", type=str, required=True, help="Output base directory")
    parser.add_argument("--iterations", type=int, default=7000, help="Training iterations")
    parser.add_argument("--config", type=str, default="quick_screening",
                       choices=list(EXPERIMENT_CONFIGS.keys()),
                       help="Experiment configuration set")
    parser.add_argument("--repo", type=str, default="gaussian-splatting",
                       help="Path to gaussian-splatting repository")
    
    args = parser.parse_args()
    
    # Run experiments
    results = run_experiment_set(
        args.scene,
        args.output,
        args.iterations,
        args.config,
        args.repo
    )
    
    # Print summary
    print_summary(results)
    
    print(f"\nAll results saved to: {args.output}")







