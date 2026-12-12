"""Render one common serialized path with Graphdeco 3DGS."""
import argparse
import sys
from types import SimpleNamespace
import time

import torch
from PIL import Image
from scene_path import WORK, PATH, N, W, H, PREVIEW, read, save, check_path
from fetch import ROOT, SOURCES, digest, locate, PLY


def sheet(paths, out, cols=2, width=480):
    height = width*9//16
    im = Image.new("RGB",(cols*width, ((len(paths)+cols-1)//cols)*height))
    for i,path in enumerate(paths):
        with Image.open(path) as frame:
            im.paste(frame.resize((width,height)),(i%cols*width,i//cols*height))
    im.save(out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["preview","frames"])
    parser.add_argument("--nvrtc",action="store_true")
    parser.add_argument("--reviewed",help="Reviewed camera SHA-256 for the full render")
    parser.add_argument("--methods",nargs="+",choices=list(SOURCES),default=list(SOURCES))
    args = parser.parse_args()
    sys.path.insert(0,str(ROOT/"gaussian-splatting"))
    if args.nvrtc:
        import runtime_cuda
        runtime_cuda.install()
    from gaussian_renderer import render
    from scene.gaussian_model import GaussianModel
    from scene.cameras import MiniCam
    from utils.graphics_utils import getProjectionMatrix
    data, checksum = read(PATH), digest(PATH)
    check_path(data)
    fx,fy = data["fov_radians"]
    projection = getProjectionMatrix(data["near"],data["far"],fx,fy).T.cuda()
    pipe = SimpleNamespace(convert_SHs_python=False, compute_cov3D_python=False,
                           antialiasing=False, debug=False)
    bg = torch.zeros(3,device="cuda")
    audit = read(WORK/"release_audit.json")
    preview = args.stage == "preview"
    backend = "repository CUDA via NVRTC" if args.nvrtc else "repository CUDA extension"
    print(checksum,backend,flush=True)
    for name in args.methods:
        start = time.time()
        folder = WORK/args.stage/name
        folder.mkdir(parents=True, exist_ok=True)
        ply = locate(name,PLY.name)
        source = digest(ply)
        if source != SOURCES[name]["files"][PLY.name]:
            raise ValueError(f"Unexpected checkpoint {ply}")
        identity = dict(camera_sha256=checksum, ply_sha256=source, renderer=backend,
                        gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                        cuda=torch.version.cuda)
        if args.stage == "frames":
            review = read(WORK/"preview"/name/"render.json")
            if args.reviewed != checksum or review["identity"] != identity:
                raise ValueError("Preview review required for this camera and model")
        model = GaussianModel(3)
        model.load_ply(str(ply),use_train_test_exp=False)
        if len(model.get_xyz) != audit[name]["gaussian_count"] or model.active_sh_degree != 3:
            raise ValueError("GaussianModel load mismatch")
        hashes = {}
        for i in (PREVIEW if preview else range(N)):
            view = torch.tensor(data["frames"][i]["w2c"],dtype=torch.float32,device="cuda").T.contiguous()
            camera = MiniCam(W,H,fy,fx,data["near"],data["far"],view,view @ projection)
            with torch.no_grad():
                rgb = render(camera,model,pipe,bg,scaling_modifier=1.,use_trained_exp=False)["render"]
                if not torch.isfinite(rgb).all():
                    raise ValueError("Invalid RGB")
                pixels = rgb.mul(255).add_(.5).clamp_(0,255).byte().permute(1,2,0).cpu().numpy()
            path = folder/f"{i:04d}.png"
            Image.fromarray(pixels).save(path,compress_level=2)
            hashes[path.name] = digest(path)
            if args.stage == "frames" and i in PREVIEW and hashes[path.name] != review["png_sha256"][path.name]:
                raise ValueError("Frame differs from the reviewed preview")
            if i%30==0:
                print(name,i,round(time.time()-start,1),"seconds",flush=True)
        del model
        torch.cuda.empty_cache()
        save(folder/"render.json",dict(identity=identity,png_sha256=hashes))
        if preview:
            sheet([folder/f"{i:04d}.png" for i in PREVIEW],WORK/f"{name}.jpg",width=640)
        print(name,"done",round(time.time()-start,1),"seconds",flush=True)



if __name__ == "__main__":
    main()
