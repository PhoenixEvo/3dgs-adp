"""Build a public, checksum-verified archive without private paths or model links."""
from zipfile import ZIP_STORED, ZipFile
from pathlib import Path
from shutil import copyfile
from scene_path import WORK, OUT, PATH, PREVIEW, read, save
from fetch import ROOT, SOURCES, digest

RELEASE = ROOT / "portfolio_exports/release"
LABELS = {"baseline":"Baseline", "adp30":"ADP G1", "adp50":"ADP G2"}


def main():
    checks = read(WORK/"checks.json")
    methods = read(WORK/"release_audit.json")
    enc = read(WORK/"encode.json")
    row = read(ROOT/"experiments/multi_scene_sota_30k_comparison.json")["results"]["bicycle"]
    camera_hash = digest(PATH)
    if camera_hash != checks["camera_sha256"] or camera_hash != digest(Path(__file__).with_name(PATH.name)):
        raise ValueError("Camera file changed since review")
    for key, label in LABELS.items():
        m = methods[key]
        m["label"] = label
        m["training_resolution"] = [1236,822]
        if row[label] != dict(gaussians=m["gaussian_count"], **{k:m[k] for k in ("psnr","ssim","lpips")}):
            raise ValueError(f"Experiment mismatch for {label}")
        full = read(WORK/"frames"/key/"render.json")
        preview = read(WORK/"preview"/key/"render.json")
        identity = full["identity"]
        if (identity != preview["identity"] or identity["camera_sha256"] != camera_hash
            or identity["ply_sha256"] != SOURCES[key]["files"]["point_cloud.ply"]):
            raise ValueError("Source mismatch")
        for i in PREVIEW:
            png = f"{i:04d}.png"
            if preview["png_sha256"][png] != full["png_sha256"][png]:
                raise ValueError("Preview differs from final render")
        m["render"] = identity
    release = RELEASE/"bicycle"
    release.mkdir(parents=True,exist_ok=True)
    names = list(checks["assets"])
    if len(names) != 12:
        raise ValueError("Incomplete validation")
    for name in names:
        if Path(name).name != name or Path(name).suffix not in (".webp",".mp4"):
            raise ValueError(name)
        if digest(OUT/name) != checks["assets"][name]["sha256"]:
            raise ValueError(f"Media changed after validation: {name}")
        copyfile(OUT/name,release/name)
    meta = dict(dataset="Mip-NeRF 360",scene="bicycle",fps=30,frame_count=180,duration_seconds=6.,
                individual_resolution=[1280,720],packed_resolution=[2560,720],
                mobile_packed_resolution=[1920,540],layout="horizontal",left_method="baseline",
                camera_path=PATH.name,trajectory_sha256=camera_hash,poster_frame_index=enc["poster"],
                methods=methods,metrics_source="experiments/multi_scene_sota_30k_comparison.json / results.bicycle",
                preview_indices=PREVIEW,rendering=dict(background_rgb=[0,0,0],antialiasing=False,
                    scaling_modifier=1.,use_trained_exp=False,sh_degree=3,world_transform="identity",
                    color="Clamped RGB rounded to nearest uint8",crop=None),
                encoding=dict(codec="libx264",preset="slow",crf=17,pixel_format="yuv420p",
                    faststart=True,color="BT.709 limited",audio=False,posters="lossless WebP",
                    ffmpeg=enc["ffmpeg"]),validation=checks)
    save(release/"metadata.json",meta)
    copyfile(PATH,release/PATH.name)
    copyfile(Path(__file__).with_name("README.md"),release/"README.md")
    report = ["# Bicycle video checks", "",
              "Each stream passed H.264, 30 fps CFR, 180 distinct frames, 6.000 s, square pixels, "
              "BT.709 yuv420p, faststart, no audio and per-frame source matching. "
              "Each WebP matches the indexed PNG pixels exactly. See metadata.json for individual checksums.", "",
              "| File | Pixels | Bytes |", "| --- | ---: | ---: |"]
    for name, a in checks["assets"].items():
        report.append(f"| {name} | {a['width']} × {a['height']} | {a['bytes']:,} |")
    report += ["", "## Loop transition", "", "| Change | 179 to 0 | Other minimum | Other maximum |",
               "| --- | ---: | ---: | ---: |"]
    for k,v in checks["trajectory"].items():
        report.append(f"| {k} | {v['seam']:.6f} | {v['min']:.6f} | {v['max']:.6f} |")
    (release/"validation_report.md").write_bytes(("\n".join(report)+"\n").encode())
    names.extend(["README.md","metadata.json",PATH.name,"validation_report.md"])
    archive = RELEASE/"bicycle.zip"
    with ZipFile(archive,"w",ZIP_STORED) as z:
        for name in names:
            z.write(release/name,"bicycle/"+name)
    with ZipFile(archive) as z:
        if z.testzip() or len(z.namelist()) != len(names):
            raise ValueError("Invalid ZIP")
    files = [archive]+[release/n for n in names if n.endswith(".mp4")]
    (RELEASE/"SHA256SUMS").write_bytes("".join(f"{digest(p)}  {p.name}\n" for p in files).encode())
    print(archive,archive.stat().st_size,digest(archive))


if __name__ == "__main__":
    main()
