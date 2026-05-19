"""
Kernel Density Estimation Module

Computes local density using Gaussian kernel with adaptive bandwidth.
"""

import torch


def compute_kde_density(positions, neighbor_indices, bandwidth='adaptive'):
    """
    Compute Kernel Density Estimation for each point.
    
    Args:
        positions: (N, 3) tensor of 3D positions
        neighbor_indices: (N, k) tensor of neighbor indices from k-NN search
        bandwidth: 'adaptive' (median distance) or float (fixed bandwidth)
    
    Returns:
        density: (N,) tensor of density values
    
    Algorithm:
        For each point i:
            1. Get k nearest neighbors
            2. Compute adaptive bandwidth h (median distance to neighbors)
            3. Sum Gaussian kernel: K(d) = exp(-0.5 * (d/h)^2)
            4. Normalize by k * (2π * h²)^(3/2)
    """
    N, k = neighbor_indices.shape
    density = torch.zeros(N, device="cuda")
    
    for i in range(N):
        # Get neighbor positions
        neighbor_pos = positions[neighbor_indices[i]]  # (k, 3)
        
        # Compute distances to all neighbors
        diffs = neighbor_pos - positions[i]  # (k, 3)
        distances = torch.norm(diffs, dim=1)  # (k,)
        
        # Adaptive bandwidth: use median distance
        if bandwidth == 'adaptive':
            h = torch.median(distances)
            # Avoid zero bandwidth
            h = torch.clamp(h, min=1e-6)
        else:
            h = bandwidth
        
        # Gaussian kernel: exp(-0.5 * (d/h)^2)
        kernel_values = torch.exp(-0.5 * (distances / h) ** 2)
        
        # Sum kernels and normalize
        # Normalization: 1 / (k * (2π * h²)^(d/2)) for d=3 dimensions
        normalization = k * torch.pow(2 * torch.pi * h * h, 1.5)
        density[i] = kernel_values.sum() / normalization
    
    return density


def compute_kde_density_vectorized(positions, neighbor_indices, bandwidth='adaptive'):
    """
    Vectorized version of KDE computation (faster).
    
    Args:
        positions: (N, 3) tensor
        neighbor_indices: (N, k) tensor
        bandwidth: 'adaptive' or float
    
    Returns:
        density: (N,) tensor
    
    Note:
        This version is more memory-intensive but faster than the loop version.
    """
    N, k = neighbor_indices.shape
    
    # Gather all neighbor positions: (N, k, 3)
    neighbor_pos = positions[neighbor_indices]
    
    # Compute all distances: (N, k)
    diffs = neighbor_pos - positions.unsqueeze(1)  # (N, k, 3)
    distances = torch.norm(diffs, dim=2)  # (N, k)
    
    # Adaptive bandwidth per point: (N,)
    if bandwidth == 'adaptive':
        h = torch.median(distances, dim=1).values  # (N,)
        h = torch.clamp(h, min=1e-6)
    else:
        h = torch.full((N,), bandwidth, device="cuda")
    
    # Gaussian kernel: (N, k)
    kernel_values = torch.exp(-0.5 * (distances / h.unsqueeze(1)) ** 2)
    
    # Sum over neighbors and normalize: (N,)
    normalization = k * torch.pow(2 * torch.pi * h * h, 1.5)
    density = kernel_values.sum(dim=1) / normalization
    
    return density

