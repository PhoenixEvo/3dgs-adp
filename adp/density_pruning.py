"""
Adaptive Density Pruning (ADP) Main Module

This is the core module that replaces opacity-based pruning with 
intelligent density-based pruning using KDE.
"""

import torch
from .knn_search import find_k_nearest_neighbors, get_available_backend
from .kde import compute_kde_density_vectorized


def compute_adaptive_density_mask(
    positions,
    opacities,
    k_neighbors=20,
    density_threshold=0.1,
    bandwidth_method='adaptive',
    combine_opacity=True,
    min_opacity=0.005,
    use_gpu=False,
    # Hybrid pruning parameters (legacy - threshold-based)
    use_hybrid=False,
    gradients=None,
    hybrid_density_weight=0.6,
    hybrid_opacity_weight=0.4,
    hybrid_gradient_weight=0.0,
    hybrid_score_threshold=0.7,
    gradient_importance_threshold=0.3,
    # NEW: Top-K Pruning Mode (RECOMMENDED for paper)
    use_topk=False,
    topk_prune_rate=0.03,          # Target: prune 3% per iteration
    topk_importance_threshold=0.3,  # Keep high-importance Gaussians
    topk_min_gaussians=50000        # Don't prune below this count
):
    """
    Compute pruning mask using Adaptive Density Pruning (ADP).
    
    This is the MAIN FUNCTION that replaces line 460 in gaussian_model.py:
        OLD: prune_mask = (self.get_opacity < min_opacity).squeeze()
        NEW: prune_mask = compute_adaptive_density_mask(...)
    
    THREE MODES AVAILABLE:
    
    1. LEGACY MODE (use_hybrid=False, use_topk=False):
       - Pure density-based or density+opacity pruning
       - Uses fixed threshold on normalized density
       - Good for: understanding density distribution
    
    2. HYBRID MODE (use_hybrid=True, use_topk=False):
       - Combines density + opacity + gradient importance
       - Uses fixed threshold on redundancy score
       - Problem: min-max normalization makes threshold tuning difficult
    
    3. TOP-K MODE (use_topk=True) - RECOMMENDED FOR PAPER:
       - Always prunes top K% most redundant Gaussians
       - Protects high-importance Gaussians (high gradient magnitude)
       - Guaranteed pruning rate, no threshold tuning needed!
       - Best for: achieving consistent compression ratios
    
    Args:
        positions: (N, 3) torch.Tensor - Gaussian center positions
        opacities: (N, 1) or (N,) torch.Tensor - Current opacity values
        k_neighbors: int - Number of neighbors for KDE (default: 20)
        density_threshold: float - For legacy mode (default: 0.1)
        bandwidth_method: str - 'adaptive' or float for fixed bandwidth
        combine_opacity: bool - For legacy mode (default: True)
        min_opacity: float - For legacy mode (default: 0.005)
        use_gpu: bool - Use GPU k-NN if available (not yet implemented)
        
        # Hybrid Mode (legacy):
        use_hybrid: bool - Enable hybrid scoring
        gradients: (N,) or (N,1) torch.Tensor - Gradient magnitudes
        hybrid_density_weight: float - Weight for density (default: 0.6)
        hybrid_opacity_weight: float - Weight for (1-opacity) (default: 0.4)
        hybrid_score_threshold: float - Redundancy threshold (default: 0.7)
        gradient_importance_threshold: float - Importance threshold (default: 0.3)
        
        # Top-K Mode (RECOMMENDED):
        use_topk: bool - Enable Top-K pruning (default: False)
        topk_prune_rate: float - Target pruning rate per iteration (default: 0.03 = 3%)
        topk_importance_threshold: float - Keep Gaussians with importance > this (default: 0.3)
        topk_min_gaussians: int - Stop pruning below this count (default: 50000)
    
    Returns:
        prune_mask: (N,) torch.BoolTensor - True = prune this Gaussian
    
    Example (Top-K Mode - RECOMMENDED):
        >>> prune_mask = compute_adaptive_density_mask(
        ...     positions, opacities,
        ...     k_neighbors=20,
        ...     use_topk=True,
        ...     gradients=xyz_gradients,
        ...     topk_prune_rate=0.03,              # Prune top 3%
        ...     topk_importance_threshold=0.3,     # Keep if gradient > 30th percentile
        ...     topk_min_gaussians=2000000         # Target ~2M final Gaussians
        ... )
    
    Example (Legacy - Pure Density):
        >>> prune_mask = compute_adaptive_density_mask(
        ...     positions, opacities,
        ...     k_neighbors=20,
        ...     density_threshold=0.007,
        ...     combine_opacity=False
        ... )
    """
    with torch.no_grad():
        return _compute_adaptive_density_mask_impl(
            positions, opacities, k_neighbors, density_threshold,
            bandwidth_method, combine_opacity, min_opacity, use_gpu,
            use_hybrid, gradients, hybrid_density_weight, hybrid_opacity_weight,
            hybrid_gradient_weight, hybrid_score_threshold, gradient_importance_threshold,
            use_topk, topk_prune_rate, topk_importance_threshold, topk_min_gaussians
        )


def _compute_adaptive_density_mask_impl(
    positions, opacities, k_neighbors, density_threshold,
    bandwidth_method, combine_opacity, min_opacity, use_gpu,
    use_hybrid, gradients, hybrid_density_weight, hybrid_opacity_weight,
    hybrid_gradient_weight, hybrid_score_threshold, gradient_importance_threshold,
    use_topk, topk_prune_rate, topk_importance_threshold, topk_min_gaussians
):
    """Internal implementation — always called under torch.no_grad()."""
    N = positions.shape[0]
    
    # Edge case: too few points
    if N < k_neighbors:
        print(f"Warning: Only {N} Gaussians, less than k={k_neighbors}. Using k={max(1, N-1)}")
        k_neighbors = max(1, N - 1)
    
    # Step 1: Find k-NN (GPU-accelerated if available)
    backend = get_available_backend()
    neighbor_indices, neighbor_distances = find_k_nearest_neighbors(
        positions, k=k_neighbors, backend='auto'
    )
    
    # Step 2: Compute KDE density
    # Use vectorized version for speed
    density = compute_kde_density_vectorized(
        positions, 
        neighbor_indices, 
        bandwidth=bandwidth_method
    )
    
    # Step 3: Normalize density to [0, 1]
    # High density = 1 (over-represented, candidate for pruning)
    # Low density = 0 (under-represented, keep)
    density_min = density.min()
    density_max = density.max()
    
    if density_max - density_min < 1e-8:
        # All densities are the same, don't prune based on density
        print("Warning: All densities are uniform, falling back to opacity pruning")
        density_normalized = torch.zeros_like(density)
    else:
        density_normalized = (density - density_min) / (density_max - density_min)
    
    # =====================================================================
    # TOP-K MODE: Always prune top K% most redundant (RECOMMENDED)
    # =====================================================================
    if use_topk:
        # Check if we should stop pruning (target reached)
        if N <= topk_min_gaussians:
            print(f"ADP-TOPK: Target reached ({N} <= {topk_min_gaussians}), no pruning")
            return torch.zeros(N, dtype=torch.bool, device=positions.device)
        
        # Normalize opacity
        opacity_squeezed = opacities.squeeze() if len(opacities.shape) > 1 else opacities
        opacity_min = opacity_squeezed.min()
        opacity_max = opacity_squeezed.max()
        if opacity_max - opacity_min < 1e-8:
            opacity_normalized = torch.zeros_like(opacity_squeezed)
        else:
            opacity_normalized = (opacity_squeezed - opacity_min) / (opacity_max - opacity_min)
        
        # Compute redundancy score (higher = more redundant)
        # High density + low opacity = redundant
        redundancy_score = (
            0.6 * density_normalized + 
            0.4 * (1.0 - opacity_normalized)
        )
        
        # Compute importance score from gradients
        if gradients is not None:
            if len(gradients.shape) > 1:
                gradient_magnitude = torch.norm(gradients, dim=-1)
            else:
                gradient_magnitude = torch.abs(gradients.squeeze())
            
            # Normalize gradient magnitude to [0, 1]
            grad_min = gradient_magnitude.min()
            grad_max = gradient_magnitude.max()
            if grad_max - grad_min < 1e-8:
                importance_score = torch.zeros_like(gradient_magnitude)
            else:
                importance_score = (gradient_magnitude - grad_min) / (grad_max - grad_min)
        else:
            # No gradients, all Gaussians equally important
            importance_score = torch.ones(N, device=positions.device) * 0.5
        
        # Compute final pruning score: redundant AND not important
        # Higher score = more likely to prune
        # Formula: redundancy * (1 - importance)
        prune_score = redundancy_score * (1.0 - importance_score)
        
        # Calculate how many to prune
        # Don't prune below target count
        max_to_prune = max(0, N - topk_min_gaussians)
        target_prune_count = int(topk_prune_rate * N)
        actual_prune_count = min(target_prune_count, max_to_prune)
        
        if actual_prune_count <= 0:
            print(f"ADP-TOPK: Near target ({N} Gaussians), no pruning needed")
            return torch.zeros(N, dtype=torch.bool, device=positions.device)
        
        # Get indices of top K candidates (highest prune_score)
        _, top_k_indices = torch.topk(prune_score, actual_prune_count)
        
        # Create pruning mask
        prune_mask = torch.zeros(N, dtype=torch.bool, device=positions.device)
        prune_mask[top_k_indices] = True
        
        # Additional safety: protect very high importance Gaussians
        # Even if selected for pruning, keep if importance > threshold
        high_importance_mask = importance_score > (1.0 - topk_importance_threshold)
        prune_mask = torch.logical_and(prune_mask, ~high_importance_mask)
        
        # Logging
        num_pruned = prune_mask.sum().item()
        avg_redundancy = redundancy_score[prune_mask].mean().item() if num_pruned > 0 else 0
        avg_importance = importance_score[prune_mask].mean().item() if num_pruned > 0 else 0
        prune_rate = num_pruned / N * 100
        
        print(f"ADP-TOPK: {num_pruned}/{N} Gaussians to prune ({prune_rate:.2f}%)")
        print(f"  Target rate: {topk_prune_rate*100:.1f}%, Min Gaussians: {topk_min_gaussians:,}")
        print(f"  Pruned avg redundancy: {avg_redundancy:.3f}, avg importance: {avg_importance:.3f}")
        
        return prune_mask
    
    # =====================================================================
    # HYBRID MODE: Multi-criteria pruning with gradient awareness (LEGACY)
    # =====================================================================
    if use_hybrid:
        # Ensure opacity is 1D
        opacity_squeezed = opacities.squeeze() if len(opacities.shape) > 1 else opacities
        
        # Normalize opacity to [0, 1]
        opacity_min = opacity_squeezed.min()
        opacity_max = opacity_squeezed.max()
        if opacity_max - opacity_min < 1e-8:
            opacity_normalized = torch.zeros_like(opacity_squeezed)
        else:
            opacity_normalized = (opacity_squeezed - opacity_min) / (opacity_max - opacity_min)
        
        # Compute redundancy score (higher = more redundant = candidate for pruning)
        # Combines high density + low opacity
        redundancy_score = (
            hybrid_density_weight * density_normalized + 
            hybrid_opacity_weight * (1.0 - opacity_normalized)
        )
        
        # Identify redundancy candidates
        redundancy_mask = redundancy_score > hybrid_score_threshold
        
        # If gradients are provided, compute importance score
        if gradients is not None and hybrid_gradient_weight > 0:
            # Compute gradient magnitude
            if len(gradients.shape) > 1:
                gradient_magnitude = torch.norm(gradients, dim=-1)
            else:
                gradient_magnitude = torch.abs(gradients)
            
            # Normalize gradient magnitude to [0, 1]
            grad_min = gradient_magnitude.min()
            grad_max = gradient_magnitude.max()
            if grad_max - grad_min < 1e-8:
                gradient_normalized = torch.zeros_like(gradient_magnitude)
            else:
                gradient_normalized = (gradient_magnitude - grad_min) / (grad_max - grad_min)
            
            # Importance score (higher gradient = more important = keep)
            importance_score = gradient_normalized
            
            # Prune if REDUNDANT and NOT IMPORTANT
            # - High redundancy score (redundant geometry + low opacity)
            # - Low importance score (not actively contributing to training)
            importance_mask = importance_score < gradient_importance_threshold
            prune_mask = torch.logical_and(redundancy_mask, importance_mask)
            
            # Logging
            num_pruned = prune_mask.sum().item()
            num_redundant = redundancy_mask.sum().item()
            num_low_importance = importance_mask.sum().item()
            avg_redundancy = redundancy_score[redundancy_mask].mean().item() if num_redundant > 0 else 0
            avg_importance = importance_score[prune_mask].mean().item() if num_pruned > 0 else 0
            
            print(f"ADP-HYBRID: {num_pruned}/{N} Gaussians to prune")
            print(f"  Redundant: {num_redundant} (score>{hybrid_score_threshold:.3f}, avg={avg_redundancy:.3f})")
            print(f"  Low-importance: {num_low_importance} (gradient<{gradient_importance_threshold:.3f})")
            print(f"  Pruned avg importance: {avg_importance:.3f}")
        else:
            # No gradient information, prune based on redundancy only
            prune_mask = redundancy_mask
            
            num_pruned = prune_mask.sum().item()
            avg_redundancy = redundancy_score[prune_mask].mean().item() if num_pruned > 0 else 0
            
            print(f"ADP-HYBRID (no gradient): {num_pruned}/{N} Gaussians to prune")
            print(f"  Redundancy score>{hybrid_score_threshold:.3f} (avg={avg_redundancy:.3f})")
            print(f"  Weights: density={hybrid_density_weight:.2f}, opacity={hybrid_opacity_weight:.2f}")
        
        return prune_mask
    
    # =====================================================================
    # LEGACY MODE: Original ADP logic
    # =====================================================================
    # Step 4: Create density-based pruning mask
    # Prune Gaussians in high-density regions (redundant)
    density_prune_mask = density_normalized > density_threshold
    
    # Step 5: Combine with opacity threshold (optional, recommended)
    if combine_opacity:
        # Ensure opacity is 1D
        opacity_squeezed = opacities.squeeze() if len(opacities.shape) > 1 else opacities
        
        # Prune ONLY if BOTH conditions are met:
        # - High density (redundant)
        # - Low opacity (not contributing much)
        opacity_prune_mask = opacity_squeezed < min_opacity
        prune_mask = torch.logical_and(density_prune_mask, opacity_prune_mask)
    else:
        # Pure density-based pruning (more aggressive)
        prune_mask = density_prune_mask
    
    # Logging for debugging
    num_pruned = prune_mask.sum().item()
    num_density_candidates = density_prune_mask.sum().item()
    if combine_opacity:
        num_opacity_candidates = opacity_prune_mask.sum().item()
        print(f"ADP: {num_pruned}/{N} Gaussians to prune "
              f"(density>{density_threshold}: {num_density_candidates}, "
              f"opacity<{min_opacity}: {num_opacity_candidates})")
    else:
        print(f"ADP: {num_pruned}/{N} Gaussians to prune (density>{density_threshold})")
    
    return prune_mask


def compute_vanilla_pruning_mask(opacities, min_opacity=0.005):
    """
    Original vanilla 3DGS pruning for comparison.
    
    Args:
        opacities: (N, 1) or (N,) tensor
        min_opacity: float threshold
    
    Returns:
        prune_mask: (N,) boolean tensor
    """
    opacity_squeezed = opacities.squeeze() if len(opacities.shape) > 1 else opacities
    prune_mask = opacity_squeezed < min_opacity
    
    num_pruned = prune_mask.sum().item()
    N = opacities.shape[0]
    print(f"Vanilla: {num_pruned}/{N} Gaussians to prune (opacity<{min_opacity})")
    
    return prune_mask

