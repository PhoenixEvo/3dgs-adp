# Bicycle orbit · GTSD 2026

[ADP repository](https://github.com/PhoenixEvo/3dgs-adp) · [Video downloads](https://github.com/PhoenixEvo/3dgs-adp/releases/tag/v1.0.0)

The orbit is a qualitative visualization. The scores in metadata.json are the original bicycle test results. The camera path contains 180 poses with a 2° parameter step. It fits a horizontal ellipse to the middle heights of 194 calibrated cameras, estimates the target from the intersection of the optical axes and fixes roll using their mean up vector. The target was lowered and the field of view widened after previewing the wheels. In rear views the bench occludes the bicycle.

## Using the videos

Each video runs for 6 seconds at 30 fps. For a slider, use one packed stream with a 16:9 display canvas. Read the left and right halves of each decoded frame using the same video timestamp. Draw the complete left view, then draw the complete right view clipped to the slider region. The handle and labels belong in the application.

| Stream | Left | Right |
| --- | --- | --- |
| Desktop, 2560 × 720 | Baseline, 1280 × 720 | ADP, 1280 × 720 |
| Mobile, 1920 × 540 | Baseline, 960 × 540 | ADP, 960 × 540 |

The WebP posters use frame 0. Mobile videos are downscaled after horizontal stacking. No independent cropping, enhancement, or exposure correction is applied.

## Replaying the original runs

The release provides videos, poses and source hashes. The training images and checkpoint files are separate. Rendering requires the exact three original runs in sources.json. Set ADP_MODELS to the directory containing the three run folders. Each needs cfg_args, cameras.json, results.json and point_cloud/iteration_30000/point_cloud.ply. The input.ply digest records the shared training input. That file is unnecessary for rendering. New training runs will have different hashes.

From the repository root, install the dependencies in docs/reproduction.md and run

```sh
python visualization/scene_path.py
python visualization/render_orbit.py preview
```

Review all 24 preview images under `.cache/orbit/preview` before continuing. The reviewed path SHA-256 for this release appears in the next command.

```sh
python visualization/render_orbit.py frames --reviewed cac6f1d80250801b5d6780e762e67dc8b8a419fe72019dbda0561bd43c18d2dc
python visualization/encode.py --poster 0
python visualization/validate.py
python visualization/package.py
```

The last step writes `portfolio_exports/release/bicycle.zip`. Encoding uses FFmpeg libx264, slow preset, CRF 17 and BT.709 limited range. The validator checks timestamps with ffprobe and decodes all frames to compare luma thumbnails with each indexed PNG, the adjacent frames and the opposite half. Set FFMPEG and FFPROBE to absolute executable paths if needed.

For the Windows inference path used to create this release, install CuPy 13.6 for CUDA 12 and append `--nvrtc` to **both** render commands. It uses the repository's forward kernels, a small column-major math adapter, PyTorch scan and stable sorting. An archived calibrated test render for each run agreed within one 8-bit level in every RGB channel. This fallback has no training support. Use the native extensions for training.
