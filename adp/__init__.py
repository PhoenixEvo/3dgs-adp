"""
Adaptive Density Pruning (ADP) Module for 3D Gaussian Splatting

This module implements intelligent density-based pruning using 
Kernel Density Estimation (KDE) to replace naive opacity thresholding.
"""

from .density_pruning import compute_adaptive_density_mask
from .knn_search import find_k_nearest_neighbors_cpu
from .kde import compute_kde_density

__version__ = "0.1.0"
__all__ = [
    "compute_adaptive_density_mask",
    "find_k_nearest_neighbors_cpu",
    "compute_kde_density"
]

