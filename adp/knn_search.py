"""
k-Nearest Neighbors Search Module

GPU-accelerated implementations with CPU fallback.
Priority order:
  1. PyTorch3D (if available) - Fast and easy to install
  2. FAISS-GPU (if available) - Fastest for large point clouds
  3. scipy cKDTree (fallback) - Always works but slow
"""

import torch
import numpy as np

# Try to import GPU-accelerated libraries
PYTORCH3D_AVAILABLE = False
FAISS_GPU_AVAILABLE = False

try:
    from pytorch3d.ops import knn_points
    PYTORCH3D_AVAILABLE = True
except ImportError:
    pass

try:
    import faiss
    # Check if GPU is available for FAISS
    if faiss.get_num_gpus() > 0:
        FAISS_GPU_AVAILABLE = True
except ImportError:
    pass


def get_available_backend():
    """Return the best available k-NN backend."""
    if PYTORCH3D_AVAILABLE:
        return "pytorch3d"
    elif FAISS_GPU_AVAILABLE:
        return "faiss-gpu"
    else:
        return "scipy-cpu"


def find_k_nearest_neighbors(positions, k=20, backend='auto'):
    """
    Find k nearest neighbors using the best available backend.
    
    Args:
        positions: (N, 3) torch tensor on CUDA
        k: number of neighbors
        backend: 'auto', 'pytorch3d', 'faiss-gpu', or 'scipy-cpu'
    
    Returns:
        indices: (N, k) torch tensor of neighbor indices on CUDA
        distances: (N, k) torch tensor of distances on CUDA
    """
    if backend == 'auto':
        backend = get_available_backend()
    
    if backend == 'pytorch3d' and PYTORCH3D_AVAILABLE:
        return find_k_nearest_neighbors_pytorch3d(positions, k)
    elif backend == 'faiss-gpu' and FAISS_GPU_AVAILABLE:
        return find_k_nearest_neighbors_faiss_gpu(positions, k)
    else:
        return find_k_nearest_neighbors_cpu(positions, k)


def find_k_nearest_neighbors_pytorch3d(positions, k=20):
    """
    GPU-accelerated k-NN using PyTorch3D.
    
    This is the RECOMMENDED method:
    - Fully GPU-native (no CPU transfer)
    - Good performance for medium-sized point clouds (< 10M points)
    - Easy to install: pip install pytorch3d
    
    Args:
        positions: (N, 3) torch tensor on CUDA
        k: number of neighbors
    
    Returns:
        indices: (N, k) torch tensor on CUDA
        distances: (N, k) torch tensor on CUDA
    """
    if not PYTORCH3D_AVAILABLE:
        raise ImportError("PyTorch3D not available. Install with: pip install pytorch3d")
    
    N = positions.shape[0]
    
    # knn_points expects (B, N, 3) format
    # Query k+1 to exclude self
    pos_batch = positions.unsqueeze(0)  # (1, N, 3)
    
    # knn_points returns squared distances
    dists_sq, indices, _ = knn_points(
        pos_batch, pos_batch, 
        K=k+1,
        return_nn=False,
        return_sorted=True
    )
    
    # Remove batch dimension and self-neighbor
    indices = indices.squeeze(0)[:, 1:]  # (N, k)
    distances = torch.sqrt(dists_sq.squeeze(0)[:, 1:])  # (N, k)
    
    return indices, distances


def find_k_nearest_neighbors_faiss_gpu(positions, k=20):
    """
    GPU-accelerated k-NN using FAISS.
    
    This is the FASTEST method for large point clouds:
    - Highly optimized by NVIDIA/Facebook
    - Excellent for > 1M points
    - Install: pip install faiss-gpu (or faiss-cpu as fallback)
    
    Args:
        positions: (N, 3) torch tensor on CUDA
        k: number of neighbors
    
    Returns:
        indices: (N, k) torch tensor on CUDA
        distances: (N, k) torch tensor on CUDA
    """
    if not FAISS_GPU_AVAILABLE:
        raise ImportError("FAISS-GPU not available. Install with: pip install faiss-gpu")
    
    N = positions.shape[0]
    
    # FAISS requires contiguous float32 numpy array
    pos_np = positions.detach().cpu().numpy().astype(np.float32)
    pos_np = np.ascontiguousarray(pos_np)
    
    # Build GPU index
    d = 3  # dimensions
    
    # Use GPU resources
    res = faiss.StandardGpuResources()
    
    # Flat L2 index (exact search)
    index_flat = faiss.IndexFlatL2(d)
    
    # Move to GPU
    gpu_index = faiss.index_cpu_to_gpu(res, 0, index_flat)
    
    # Add vectors
    gpu_index.add(pos_np)
    
    # Search (k+1 to exclude self)
    distances_np, indices_np = gpu_index.search(pos_np, k + 1)
    
    # Remove self (first column)
    indices_np = indices_np[:, 1:]
    distances_np = np.sqrt(distances_np[:, 1:])  # FAISS returns squared distances
    
    # Convert to torch on CUDA
    indices = torch.from_numpy(indices_np).long().cuda()
    distances = torch.from_numpy(distances_np).float().cuda()
    
    return indices, distances


def find_k_nearest_neighbors_faiss_gpu_batched(positions, k=20, batch_size=500000):
    """
    Batched FAISS-GPU k-NN for very large point clouds.
    
    Use this if you have > 5M points and OOM issues.
    
    Args:
        positions: (N, 3) torch tensor on CUDA
        k: number of neighbors
        batch_size: process this many points at a time
    
    Returns:
        indices: (N, k) torch tensor on CUDA
        distances: (N, k) torch tensor on CUDA
    """
    if not FAISS_GPU_AVAILABLE:
        raise ImportError("FAISS-GPU not available")
    
    N = positions.shape[0]
    
    # Prepare data
    pos_np = positions.detach().cpu().numpy().astype(np.float32)
    pos_np = np.ascontiguousarray(pos_np)
    
    # Build index once
    d = 3
    res = faiss.StandardGpuResources()
    index_flat = faiss.IndexFlatL2(d)
    gpu_index = faiss.index_cpu_to_gpu(res, 0, index_flat)
    gpu_index.add(pos_np)
    
    # Allocate output
    all_indices = np.zeros((N, k), dtype=np.int64)
    all_distances = np.zeros((N, k), dtype=np.float32)
    
    # Process in batches
    for start in range(0, N, batch_size):
        end = min(start + batch_size, N)
        batch = pos_np[start:end]
        
        distances_batch, indices_batch = gpu_index.search(batch, k + 1)
        
        all_indices[start:end] = indices_batch[:, 1:]
        all_distances[start:end] = np.sqrt(distances_batch[:, 1:])
    
    # Convert to torch
    indices = torch.from_numpy(all_indices).long().cuda()
    distances = torch.from_numpy(all_distances).float().cuda()
    
    return indices, distances


def find_k_nearest_neighbors_cpu(positions, k=20):
    """
    CPU k-NN using scipy cKDTree (fallback).
    
    This is SLOW but always works:
    - Requires CPU-GPU data transfer
    - Good for small point clouds (< 100K)
    - Fallback when GPU libraries unavailable
    
    Args:
        positions: (N, 3) torch tensor on CUDA
        k: number of neighbors
    
    Returns:
        indices: (N, k) torch tensor on CUDA
        distances: (N, k) torch tensor on CUDA
    """
    from scipy.spatial import cKDTree
    
    # Move to CPU
    pos_cpu = positions.detach().cpu().numpy()
    
    # Build KD-tree
    tree = cKDTree(pos_cpu)
    
    # Query k+1 neighbors
    distances, indices = tree.query(pos_cpu, k=k+1)
    
    # Remove self
    distances = distances[:, 1:]
    indices = indices[:, 1:]
    
    # Convert to torch on CUDA
    indices_tensor = torch.from_numpy(indices).long().cuda()
    distances_tensor = torch.from_numpy(distances).float().cuda()
    
    return indices_tensor, distances_tensor


# Benchmark utility
def benchmark_knn_backends(num_points=100000, k=20, num_runs=3):
    """
    Benchmark available k-NN backends.
    
    Usage:
        from adp.knn_search import benchmark_knn_backends
        benchmark_knn_backends(num_points=1000000, k=20)
    """
    import time
    
    print("="*60)
    print(f"K-NN BENCHMARK: {num_points:,} points, k={k}")
    print("="*60)
    print(f"Available backends:")
    print(f"  PyTorch3D: {'YES' if PYTORCH3D_AVAILABLE else 'NO'}")
    print(f"  FAISS-GPU: {'YES' if FAISS_GPU_AVAILABLE else 'NO'}")
    print(f"  scipy-CPU: YES (always available)")
    print("="*60)
    
    # Generate test data
    positions = torch.randn(num_points, 3).cuda()
    
    backends = []
    if PYTORCH3D_AVAILABLE:
        backends.append(('pytorch3d', find_k_nearest_neighbors_pytorch3d))
    if FAISS_GPU_AVAILABLE:
        backends.append(('faiss-gpu', find_k_nearest_neighbors_faiss_gpu))
    backends.append(('scipy-cpu', find_k_nearest_neighbors_cpu))
    
    results = {}
    
    for name, func in backends:
        times = []
        for i in range(num_runs):
            torch.cuda.synchronize()
            start = time.time()
            indices, distances = func(positions, k)
            torch.cuda.synchronize()
            elapsed = time.time() - start
            times.append(elapsed)
        
        avg_time = sum(times) / len(times)
        results[name] = avg_time
        print(f"{name:15} : {avg_time:.3f}s (avg of {num_runs} runs)")
    
    # Show speedup
    if 'scipy-cpu' in results and len(results) > 1:
        cpu_time = results['scipy-cpu']
        print("-"*60)
        for name, t in results.items():
            if name != 'scipy-cpu':
                speedup = cpu_time / t
                print(f"{name:15} : {speedup:.1f}x faster than scipy-cpu")
    
    print("="*60)
    return results
