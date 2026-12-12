"""Inference-only NVRTC binding for this checkout's forward rasterizer when MSVC is absent.

The project Python renderer, autograd forward, model loader and CUDA kernel bodies
are used directly. Supply the small column-major math subset required by the
kernels without host C++ headers. PyTorch handles the inclusive scan and stable
tile/depth sort on the same CUDA stream. No backward or training entry points.
"""
from pathlib import Path
import sys
import types
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
SUB = ROOT / "gaussian-splatting/submodules/diff-gaussian-rasterization"
sys.path.insert(0, str(ROOT / ".cache/orbit/deps"))
import cupy as cp

MATH = """
typedef unsigned int uint32_t;
typedef unsigned long long uint64_t;
namespace glm {
struct vec3 {
    float x,y,z;
    __device__ void operator+=(float a){x+=a;y+=a;z+=a;}
};
using vec4 = float4;
__device__ vec3 operator+(vec3 a, vec3 b){return {a.x+b.x,a.y+b.y,a.z+b.z};}
__device__ vec3 operator-(vec3 a, vec3 b){return {a.x-b.x,a.y-b.y,a.z-b.z};}
__device__ vec3 operator*(float b, vec3 a){return {a.x*b,a.y*b,a.z*b};}
__device__ vec3 operator/(vec3 a, float b){return {a.x/b,a.y/b,a.z/b};}
__device__ float length(vec3 a){return sqrtf(a.x*a.x+a.y*a.y+a.z*a.z);}
__device__ vec3 max(vec3 a,float b){return {fmaxf(a.x,b),fmaxf(a.y,b),fmaxf(a.z,b)};}
struct mat3 {
    float m[3][3];
    __device__ mat3(float a,float b,float c,float d,float e,float f,float g,float h,float i)
        :m{{a,b,c},{d,e,f},{g,h,i}}{}
    __device__ mat3(float s):mat3(s,0,0,0,s,0,0,0,s){}
    __device__ float* operator[](int i){return m[i];}
};
__device__ mat3 transpose(mat3 a){
    return {a[0][0],a[1][0],a[2][0],a[0][1],a[1][1],a[2][1],a[0][2],a[1][2],a[2][2]};
}
__device__ mat3 operator*(mat3 a,mat3 b){
    mat3 c(0);
    for(int i=0;i<3;i++) for(int j=0;j<3;j++)
        c[i][j]=a[0][j]*b[i][0]+a[1][j]*b[i][1]+a[2][j]*b[i][2];
    return c;
}
}
"""


def compile_kernels():
    src = SUB / "cuda_rasterizer"
    aux = (src / "auxiliary.h").read_text().replace('#include "stdio.h"', '')
    aux = aux.replace('#include "config.h"', (src / "config.h").read_text())
    fw = (src / "forward.cu").read_text().split("void FORWARD::render(")[0]
    fw = fw[fw.index("#include <cooperative_groups.h>"):]
    fw = fw.replace("#include <cooperative_groups/reduce.h>", "")
    tiles = (src / "rasterizer_impl.cu").read_text()
    tiles = tiles[tiles.index("__global__ void duplicateWithKeys"):tiles.index("void CudaRasterizer::Rasterizer::markVisible")]
    # Pass dim3 as three scalars so the Python driver need not pack C++ structs.
    code = (fw + tiles).replace("const dim3 grid,", "int gx, int gy, int gz,")
    code = code.replace("dim3 grid)", "int gx, int gy, int gz)")
    code = code.replace("grid.x", "gx").replace(", grid);", ", dim3(gx,gy,gz));")
    names = ("preprocessCUDA<3>", "duplicateWithKeys", "identifyTileRanges", "renderCUDA<3>")
    mod = cp.RawModule(code=MATH+aux+"\n"+code, options=("--std=c++17",), name_expressions=names)
    return [mod.get_function(k) for k in names]


def call(kernel, grid, block, *args):
    args = [x.contiguous() if isinstance(x, torch.Tensor) else x for x in args]
    def arg(x):
        if isinstance(x, torch.Tensor):
            if not x.is_cuda or not x.is_contiguous():
                raise ValueError("Expected contiguous CUDA tensor")
            return np.uint64(x.data_ptr())
        if x is None:
            return np.uint64(0)
        if isinstance(x, bool):
            return np.uint8(x)
        if isinstance(x, int):
            return np.int32(x)
        return np.float32(x)
    kernel(grid, block, tuple(map(arg, args)), stream=cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream))


def rasterize(bg, xyz, colors, opacity, scale, rotation, modifier, cov, view, proj,
              tx, ty, h, w, sh, degree, camera, prefilter, aa, debug):
    if colors.numel() or cov.numel() or degree != 3 or prefilter or debug:
        raise ValueError("Expected SH3 inference with CUDA covariance and no prefilter")
    prep, keys, ranges, render = kernels
    n = len(xyz)
    grid = ((w+15)//16, (h+15)//16, 1)
    blocks = ((n+255)//256,)
    def buf(*shape, dtype=torch.float32):
        return torch.empty(shape, dtype=dtype, device="cuda")
    touched, radii = [buf(n, dtype=torch.int32) for _ in range(2)]
    xy, depths, rgb, conic = buf(n, 2), buf(n), buf(n, 3), buf(n, 4)
    call(prep, blocks, (256,), n, degree, sh.shape[1], xyz, scale, float(modifier),
         rotation, opacity, sh, buf(n, 3, dtype=torch.bool), None, None,
         view, proj, camera, w, h, tx, ty, w/(2*tx), h/(2*ty), radii,
         xy, depths, buf(n, 6), rgb, conic, *grid, touched, prefilter, aa)
    offsets = touched.cumsum(0, dtype=torch.int32)
    m = int(offsets[-1])
    if m <= 0:
        raise RuntimeError("No visible Gaussians")
    k, v = buf(m, dtype=torch.int64), buf(m, dtype=torch.int32)
    call(keys, blocks, (256,), n, xy, depths, offsets, k, v, radii, *grid)
    ordered, ids = torch.sort(k, stable=True)
    tiles = buf(grid[0]*grid[1], 2, dtype=torch.int32).zero_()
    call(ranges, ((m+255)//256,), (256,), m, ordered, tiles)
    out, inv = buf(3,h,w), buf(1,h,w)
    call(render, grid, (16,16), tiles, v[ids], w, h, xy, rgb, conic, buf(h,w),
         buf(h,w,dtype=torch.int32), bg, out, depths, inv)
    return m, out, radii, None, None, None, inv


def install():
    global kernels
    torch.cuda.init()
    kernels = compile_kernels()
    sys.path.insert(0, str(SUB))
    mod = types.ModuleType("diff_gaussian_rasterization._C")
    mod.rasterize_gaussians = rasterize
    sys.modules[mod.__name__] = mod
    # GaussianModel imports a training-only initializer unconditionally.
    knn = types.ModuleType("simple_knn._C")
    def unavailable(*args):
        raise RuntimeError("Training unavailable in the inference binding")
    knn.distCUDA2 = unavailable
    sys.modules[knn.__name__] = knn


if __name__ == "__main__":
    install()
    print(kernels)
