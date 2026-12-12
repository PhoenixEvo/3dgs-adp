"""Camera fit, source auditing and loop diagnostics for Mip-NeRF 360 bicycle."""
from pathlib import Path
import ast
import json
import numpy as np
from plyfile import PlyData
from fetch import ROOT, SOURCES, PLY, digest, locate

WORK = ROOT / ".cache/orbit"
OUT = ROOT / "portfolio_exports/bicycle"
PATH = OUT / "camera_path.json"
N, W, H = 180, 1280, 720
PREVIEW = [0, 23, 45, 68, 90, 113, 135, 158]


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(obj, indent=2, allow_nan=False)+"\n").encode())


def read(path):
    return json.loads(path.read_bytes())


def audit():
    methods = {}
    for name, record in SOURCES.items():
        files = {f: locate(name, f) for f in record["files"] if f != "input.ply"}
        for f, path in files.items():
            if digest(path) != record["files"][f]:
                raise ValueError(f"Unverified source {path}")
        cfg = ast.parse(files["cfg_args"].read_text(), mode="eval").body
        cfg = {k.arg: ast.literal_eval(k.value) for k in cfg.keywords}
        run = cfg.pop("model_path")
        if not run.endswith("/"+record["run"]):
            raise ValueError("Mismatched run")
        cfg["source_path"] = "mip-nerf-360/bicycle" if cfg["source_path"].replace("\\", "/").endswith("/mip-nerf-360/bicycle") else None
        if not cfg["source_path"]:
            raise ValueError("Expected Mip-NeRF 360 bicycle")
        calibration = (cfg, record["files"]["cameras.json"], record["files"]["input.ply"])
        if name == "baseline":
            reference = calibration
        if calibration != reference:
            raise ValueError("Incompatible capture or settings")
        ply = files[PLY.name]
        vertices = PlyData.read(str(ply))["vertex"].data
        fields = ["x", "y", "z", "nx", "ny", "nz"]
        for group, count in (("f_dc",3), ("f_rest",45), ("scale",3), ("rot",4)):
            fields.extend(f"{group}_{j}" for j in range(count))
        fields.append("opacity")
        if set(vertices.dtype.names) != set(fields) or vertices.dtype.itemsize != 248:
            raise ValueError(f"Invalid SH3 schema in {ply}")
        for i in range(0, len(vertices), 65536):
            if not np.isfinite(vertices[i:i+65536].view("<f4")).all():
                raise ValueError(f"Nonfinite attributes in {ply}")
        n = len(vertices)
        if name == "baseline":
            baseline = n
        results = read(files["results.json"])["ours_30000"]
        methods[name] = dict(run=record["run"], gaussian_count=n, iteration=30000,
                             actual_reduction_percent=100*(baseline-n)/baseline,
                             training=cfg, source_ply=record["run"]+"/"+PLY.as_posix(),
                             source_metrics=record["run"]+"/results.json",
                             sha256=record["files"],
                             **{k.lower(): results[k] for k in ["PSNR","SSIM","LPIPS"]})
        print(name, n, methods[name]["actual_reduction_percent"], flush=True)
    return methods


def unit(x):
    return x / np.linalg.norm(x)


def trajectory(zoom=0.9, lift=-0.74, height=0.72):
    cams = sorted(read(locate("baseline","cameras.json")), key=lambda c:c["img_name"])
    p = np.array([c["position"] for c in cams])
    rot = np.array([c["rotation"] for c in cams])
    up = unit(-rot[:,:,1].mean(axis=0))
    # Least-squares intersection of the calibrated optical axes.
    normal = np.eye(3) - rot[:,:,2,None] * rot[:,None,:,2]
    focus = np.linalg.solve(normal.sum(0), np.einsum("ijk,ik->j", normal,p))
    x = unit(np.cross(up,np.cross(p[0]-focus,up)))
    basis = np.stack([x,np.cross(up,x)],axis=1)
    z = (p-focus) @ up
    q = (p-focus) @ basis
    middle = q[(z>=np.quantile(z,.24)) & (z<=np.quantile(z,.71))]
    a,b = middle.T
    # Fit a translated conic x' A x + b' x = 1, then sample its symmetric square root.
    u,v,w,s,t = np.linalg.lstsq(np.stack([a*a,2*a*b,b*b,a,b],axis=1),np.ones(len(a)),rcond=None)[0]
    mat = np.array([[u,v],[v,w]])
    center = -.5*np.linalg.solve(mat, [s,t])
    eig, axes = np.linalg.eigh(mat)
    radii = np.sqrt((1+center@mat@center)/eig)
    ellipse = axes @ np.diag(radii) @ axes.T
    target = focus + lift*up
    theta = np.arange(N)*2*np.pi/N
    points = focus + up*height + (center + np.stack([np.cos(theta),np.sin(theta)],1)@ellipse)@basis.T
    # Widen horizontal coverage slightly to keep both wheels within the 16:9 frame.
    focal = float(np.median([c["fx"]/c["width"] for c in cams])*W*zoom)
    frames = []
    for i, pos in enumerate(points):
        forward = unit(target-pos)
        right = unit(np.cross(forward,up))
        c2w = np.eye(4)
        c2w[:3,:3] = np.stack([right,np.cross(forward,right),forward],1)
        c2w[:3,3] = pos
        frames.append(dict(index=i, degrees=2*i, c2w=c2w.tolist(), w2c=np.linalg.inv(c2w).tolist()))
    return dict(convention="Unmodified COLMAP world. Row-major matrices on column vectors. Camera +X right, +Y down, +Z forward. Pixel centers at i+0.5,j+0.5.",
                fit="Middle 24th to 71st height percentiles, horizontal least-squares ellipse. Uniform 2*pi*i/180 eccentric angle. Fixed optical-axis least-squares target plus lift.",
                camera_sha256=digest(locate("baseline","cameras.json")), calibrated_views=len(p),
                up=up.tolist(), target=target.tolist(), semiaxes=radii.tolist(),
                max_distance_to_capture=float(np.linalg.norm(points[:,None]-p,axis=-1).min(1).max()),
                fit_parameters=dict(zoom=zoom, lift=lift,height=height),
                resolution=[W,H], fx=focal,fy=focal,cx=W/2,cy=H/2,
                fov_radians=(2*np.arctan(np.array([W,H])/(2*focal))).tolist(),
                near=.01,far=100.,frames=frames)


def check_path(data):
    frames = data["frames"]
    a = np.array([f["c2w"] for f in frames])
    b = np.array([f["w2c"] for f in frames])
    r = a[:,:3,:3]
    if ([f["index"] for f in frames] != list(range(N)) or
        not np.allclose(a@b,np.eye(4)) or not np.allclose(np.linalg.det(r),1) or
        not np.allclose(r.transpose(0,2,1)@r,np.eye(3))):
        raise ValueError("Invalid camera matrices")
    distance = np.linalg.norm(np.roll(a,-1,0)[:,:3,3]-a[:,:3,3],axis=1)
    angle = np.degrees(np.arccos(np.clip(((np.roll(r,-1,0)*r).sum((1,2))-1)/2,-1,1)))
    result = {}
    for k,x in [("displacement",distance),("orientation_degrees", angle)]:
        if x.min() < .7*np.median(x) or x.max() > 1.3*np.median(x):
            raise ValueError("Discontinuous camera path")
        result[k] = dict(seam=float(x[-1]), min=float(x[:-1].min()), max=float(x[:-1].max()),
                         median=float(np.median(x[:-1])))
    return result


if __name__ == "__main__":
    save(WORK/"release_audit.json",audit())
    data = trajectory()
    print(data["semiaxes"],data["max_distance_to_capture"],check_path(data))
    published = Path(__file__).with_name("camera_path.json")
    if not np.allclose([p["c2w"] for p in data["frames"]],
                       [p["c2w"] for p in read(published)["frames"]], atol=1e-8, rtol=0):
        raise ValueError("Fit differs from the published calibration")
    PATH.parent.mkdir(parents=True, exist_ok=True)
    PATH.write_bytes(published.read_bytes())
    print("Reviewed camera SHA-256", digest(PATH))
