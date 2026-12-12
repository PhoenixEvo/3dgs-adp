"""Encode only reviewed lossless frames, with no intermediate video transcodes."""
import argparse
import os
import shutil
import subprocess
import time

from PIL import Image
from scene_path import WORK, OUT, PATH, W, H, N, read, save, check_path
from fetch import SOURCES, digest

FRAMES = WORK/"frames"


def encoder():
    binary = os.environ.get("FFMPEG") or shutil.which("ffmpeg")
    try:
        if binary and b"libx264 " in subprocess.check_output([binary,"-hide_banner","-encoders"]):
            return binary
    except FileNotFoundError:
        pass
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


FFMPEG = encoder()
SPECS = {name:([name],W,H) for name in SOURCES}
for variant in ("adp30","adp50"):
    slug = "bicycle-baseline-vs-"+variant
    SPECS[slug] = (["baseline",variant], W*2,H)
    SPECS[slug+"-mobile"] = (["baseline",variant],1920,540)


def verify_frames():
    check_path(read(PATH))
    backends = set()
    expected = [f"{i:04d}.png" for i in range(N)]
    for method, record in SOURCES.items():
        folder = FRAMES/method
        log = read(folder/"render.json")
        identity = log["identity"]
        if (identity["camera_sha256"] != digest(PATH) or
            identity["ply_sha256"] != record["files"]["point_cloud.ply"] or
            sorted(p.name for p in folder.glob("*.png")) != expected):
            raise ValueError(f"Source mismatch {method}")
        backends.add(identity["renderer"])
        seen = set()
        for filename in expected:
            sha = digest(folder/filename)
            with Image.open(folder/filename) as im:
                if im.size != (W,H) or im.mode != "RGB":
                    raise ValueError("Expected full-resolution RGB PNG")
            if sha in seen or log["png_sha256"][filename] != sha:
                raise ValueError(f"Changed or duplicate PNG {method}/{filename}")
            seen.add(sha)
    if len(backends) != 1:
        raise ValueError("Inconsistent rendering")


def encode(slug,methods,w,h,poster):
    cmd = [FFMPEG,"-hide_banner","-loglevel","error","-y"]
    for method in methods:
        cmd += ["-framerate","30","-start_number","0","-i",str(FRAMES/method/"%04d.png")]
    stack = "[0:v][1:v]hstack=inputs=2," if len(methods)==2 else "[0:v]"
    filters = (stack+f"scale={w}:{h}:flags=bicubic+accurate_rnd:in_range=full:out_range=limited:out_color_matrix=bt709,"
               "format=yuv420p,setsar=1[v]")
    cmd += ["-filter_complex",filters,"-map","[v]","-an","-frames:v",str(N),
            "-c:v","libx264","-preset","slow","-crf","17","-pix_fmt","yuv420p",
            "-colorspace","bt709","-color_primaries","bt709","-color_trc","bt709","-color_range","tv",
            "-r","30","-video_track_timescale","30000","-movflags","+faststart",str(OUT/(slug+".mp4"))]
    start = time.time()
    subprocess.run(cmd,check=True)
    print(slug,round(time.time()-start,1),"s",flush=True)
    if h == H:
        canvas = Image.new("RGB",(w,h))
        for j,method in enumerate(methods):
            with Image.open(FRAMES/method/f"{poster:04d}.png") as im:
                canvas.paste(im,(j*W,0))
        canvas.save(OUT/(slug+"-poster.webp"),lossless=True,method=5)
    return cmd


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--poster", type=int, required=True, choices=range(N),metavar="INDEX")
    a = parser.parse_args()
    verify_frames()
    commands = {}
    for slug,spec in SPECS.items():
        commands[slug] = encode(slug,*spec,a.poster)
    save(WORK/"encode.json",dict(commands=commands,poster=a.poster,
                                 ffmpeg=subprocess.check_output([FFMPEG,"-version"],text=True).splitlines()[0]))
