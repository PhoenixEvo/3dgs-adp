"""Check camera, sources, decoded timestamps and visual identity of every half."""
from fractions import Fraction
import hashlib
import json
import os
import subprocess

import cv2
import numpy as np
from PIL import Image

from encode import SPECS, FRAMES, verify_frames, FFMPEG
from scene_path import PATH, N, H, W, WORK, OUT, read, save, check_path, PREVIEW
from fetch import SOURCES, digest

FFPROBE = os.environ.get("FFPROBE","ffprobe")


def require(value, label):
    if not value:
        raise ValueError(label)


def probe(path,w,h):
    cmd = [FFPROBE,"-v","error","-show_streams","-show_format","-count_frames",
           "-show_frames","-show_entries","frame=best_effort_timestamp,pkt_duration,duration",
           "-of","json",str(path)]
    data = json.loads(subprocess.check_output(cmd))
    s, = data["streams"]
    tb = Fraction(s["time_base"])
    frames = data["frames"]
    expect = dict(codec_type="video",codec_name="h264",pix_fmt="yuv420p",width=w,height=h,
                  sample_aspect_ratio="1:1",color_range="tv",color_space="bt709",
                  color_transfer="bt709",color_primaries="bt709")
    for key,value in expect.items():
        require(s.get(key)==value,(key,value,s.get(key)))
    require(int(s["nb_read_frames"])==len(frames)==N,"frame count")
    require(Fraction(s["avg_frame_rate"])==Fraction(s["r_frame_rate"])==30,"CFR")
    require(Fraction(data["format"]["duration"])==int(s["duration_ts"])*tb==6,"duration")
    for i,f in enumerate(frames):
        require(int(f["best_effort_timestamp"])*tb==Fraction(i,30),"timestamp")
        require(int(f.get("duration",f.get("pkt_duration")))*tb==Fraction(1,30),"frame duration")
    boxes = []
    with path.open("rb") as fp:
        while fp.tell() < path.stat().st_size:
            size = int.from_bytes(fp.read(4),"big")
            boxes.append(fp.read(4))
            require(size>=8,"invalid box size")
            fp.seek(size-8,1)
    require(boxes.index(b"moov") < boxes.index(b"mdat"),"faststart")
    return dict(expect,frames=N,fps=30,seconds=6.,time_base=str(tb),faststart=True,audio=False)


def thumbnail(image):
    return cv2.resize(image,(320,180),interpolation=cv2.INTER_AREA)


def source_views():
    refs = {}
    for name in SOURCES:
        images = []
        for i in range(N):
            rgb = cv2.imread(str(FRAMES/name/f"{i:04d}.png"))
            images.append(thumbnail(rgb) @ np.array([.0722,.7152,.2126],np.float32)*(219/255)+16)
        refs[name] = np.stack(images)
    return refs


def check_pixels(path,methods,w,h,refs):
    # Decode native YUV. Use small luma fingerprints to verify index and placement.
    cmd = [FFMPEG,"-v","error","-xerror","-i",str(path),"-vsync","0",
           "-pix_fmt","yuv420p","-f","rawvideo","-"]
    seen, errors, gaps, motion = set(), [], [], []
    with subprocess.Popen(cmd,stdout=subprocess.PIPE) as proc:
        for i in range(N):
            raw = proc.stdout.read(w*h*3//2)
            require(len(raw)==w*h*3//2,"short decode")
            seen.add(hashlib.sha256(raw).digest())
            y = np.frombuffer(raw,dtype=np.uint8,count=w*h).reshape(h,w)
            parts = [thumbnail(x).astype(np.float32) for x in np.hsplit(y,len(methods))]
            for j,m in enumerate(methods):
                diff = lambda ref: float(np.mean(np.abs(parts[j]-ref)))
                error = diff(refs[m][i])
                require(error < 5 and error < min(diff(refs[m][(i+step)%N]) for step in (-1,1)),
                        (path.name,m,i,"index mismatch",error))
                errors.append(error)
                if len(methods)==2:
                    gaps.append(diff(refs[methods[1-j]][i])-error)
            full = np.hstack(parts)
            if i:
                motion.append(float(np.mean(np.abs(full-prev))))
            else:
                first = full
            prev = full
        require(not proc.stdout.read(1) and proc.wait()==0,"unexpected extra frame or decode failure")
    require(len(seen)==N,"duplicate frame")
    if gaps:
        require(min(gaps)>0,("incorrect side",min(gaps)))
    seam = float(np.mean(np.abs(prev-first)))
    return dict(distinct_frames=len(seen),max_luma_thumbnail_error=max(errors),
                correct_sides=len(gaps)//2 if gaps else None, seam_luma_change=seam,
                median_luma_change=float(np.median(motion)), adjacent_luma_range=[min(motion),max(motion)])


def validate():
    verify_frames()
    logs = read(WORK/"encode.json")
    refs = source_views()
    results = {}
    for slug,(methods,w,h) in SPECS.items():
        path = OUT/(slug+".mp4")
        result = probe(path,w,h)
        result.update(check_pixels(path,methods,w,h,refs))
        results[path.name] = dict(result,methods=methods,bytes=path.stat().st_size,sha256=digest(path))
        if h==H:
            pic = OUT/(slug+"-poster.webp")
            with Image.open(pic) as im:
                require(im.size==(w,h) and im.format=="WEBP","poster size")
                for j,m in enumerate(methods):
                    with Image.open(FRAMES/m/f"{logs['poster']:04d}.png") as png:
                        require(im.crop((W*j,0,W*(j+1),H)).tobytes()==png.tobytes(),"poster mismatch")
            results[pic.name] = dict(bytes=pic.stat().st_size,sha256=digest(pic),width=w,height=h)
        print(path.name,"OK",result,flush=True)
    save(WORK/"checks.json",dict(trajectory=check_path(read(PATH)),camera_sha256=digest(PATH),
         assets=results,ffprobe=subprocess.check_output([FFPROBE,"-version"],text=True).splitlines()[0]))


if __name__ == "__main__":
    validate()
